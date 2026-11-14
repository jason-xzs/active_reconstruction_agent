"""Configurable high-level model action gateway.

The simulator validates and executes actions locally. API failures stop the run;
deterministic actions are only enabled explicitly for local smoke tests.
"""
from __future__ import annotations

import json
import base64
import os
import urllib.request
import urllib.error
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any
from runtime.credentials import astra_key
from runtime.response_protocol import normalize_response, ResponseServiceError, wait_for_service_retry, service_attempts, service_retry_exhausted, is_transient_service_error


@dataclass
class AgentConfig:
    base_url: str | None = None
    chat_url: str | None = None
    api_key: str | None = field(default=None, repr=False)
    model: str = "gpt-6-astra"
    reasoning_effort: str = "high"
    api_style: str = "responses"
    timeout_s: float = 180.0

    @classmethod
    def from_env(cls, role: str | None = None) -> "AgentConfig":
        if role not in (None,'action','perception','reconstruction'):raise ValueError('Unknown model role')
        prefix='AGENT_'+role.upper() if role else 'AGENT'
        model = os.getenv(prefix+'_MODEL', os.getenv("AGENT_MODEL", os.getenv("GPT6_ASTRA_MODEL", "gpt-6-astra"))).strip()
        # Accept the user's model + effort shorthand, but send separate fields.
        effort = os.getenv(prefix+'_REASONING_EFFORT',os.getenv("AGENT_REASONING_EFFORT", os.getenv("GPT6_ASTRA_REASONING_EFFORT", "high")))
        if model.endswith(" high"):
            model, effort = model[:-5].strip(), "high"
        return cls(
            base_url=os.getenv("GPT6_ASTRA_BASE_URL"),
            chat_url=os.getenv("GPT6_ASTRA_CHAT_URL") or os.getenv("GPT6_ASTRA_ENDPOINT"),
            api_key=astra_key(required=False),
            model=model, reasoning_effort=effort,
            api_style=os.getenv("GPT6_ASTRA_API_STYLE", "responses"),
            timeout_s=float(os.getenv("GPT6_ASTRA_TIMEOUT", "180")),
        )


class AgentAPIError(RuntimeError):
    """A failed API decision must never be executed as a local robot action."""


def classify_http_error(exc: urllib.error.HTTPError) -> dict[str, Any]:
    """Allowlisted classifications only: never log raw provider error messages."""
    from runtime.response_protocol import http_error_diagnostic
    return http_error_diagnostic(exc)


class AstraAgent:
    """Strict API control; local policy is available only with enabled=False."""

    def __init__(self, config: AgentConfig | None = None, enabled: bool = True, audit_path: Path | None = None):
        self.config = config or AgentConfig.from_env('action')
        self.enabled = enabled
        if enabled and not ((self.config.base_url or self.config.chat_url) and self.config.api_key):
            raise AgentAPIError("Missing endpoint/key; use --no-api explicitly for a local run")
        self.calls = 0
        self.successes = 0
        self.failures = 0
        self.fallbacks = 0
        self.last_error: str | None = None
        self.last_diagnostic: dict[str, Any] = {}
        self.audit_path = audit_path
        self.last_image_count = 0
        self.last_response_model = None

    def _record(self, action: dict[str, Any], source: str) -> dict[str, Any]:
        result = {**action, "policy_source": source, "api_error_type": self.last_error}
        event = {"attempts": self.calls, "successes": self.successes,
                 "failures": self.failures, "fallbacks": self.fallbacks,
                 "candidate_id": action.get("candidate_id"),
                 "selection_reason": action.get("selection_reason"),
                 "policy_source": source, "error_type": self.last_error,
                 "diagnostic": self.last_diagnostic,
                 "model": self.config.model, "reasoning_effort": self.config.reasoning_effort,
                 "response_model": self.last_response_model, "image_count": self.last_image_count}
        if self.audit_path is not None:
            with self.audit_path.open("a") as stream:
                stream.write(json.dumps(event, ensure_ascii=False) + "\n")
        print(f"[agent] source={source} attempts={self.calls} successes={self.successes} "
              f"failures={self.failures} fallbacks={self.fallbacks} error={self.last_error}", flush=True)
        return result

    def choose_action(self, observation: dict[str, Any], candidates: list[dict[str, Any]],
                      image_paths: list[Path] | None = None) -> dict[str, Any]:
        self.last_error = None
        self.last_diagnostic = {}
        self.last_image_count = len(image_paths or [])
        self.last_response_model = None
        fallback = candidates[0] if candidates else {"tool": "stop", "reason": "no candidates"}
        if not candidates:
            return self._record(fallback, "no_candidates")
        if not self.enabled:
            self.fallbacks += 1
            return self._record(fallback, "local_fallback")
        self.calls += 1
        if self.audit_path is not None:
            import hashlib
            image_sources=[dict(path=str(path),sha256=hashlib.sha256(path.read_bytes()).hexdigest())
                for path in image_paths or []]
            with self.audit_path.with_name('candidate_decision_inputs.jsonl').open('a') as stream:
                stream.write(json.dumps(dict(attempt=self.calls,observation=observation,candidates=candidates,
                    images=image_sources,GT_input=False,
                    scope='Checked measured-state candidate decision input; no credentials or image payloads.'),ensure_ascii=False)+'\n')
        prompt = {
            "task": "Actively reconstruct the held object with two Franka arms.",
            "observation": observation,
            "candidates": candidates,
            "output_schema": {"tool": "string", "candidate_id": "string", "reason": "string"},
        }
        messages = [
            {"role": "system", "content": "Return JSON only. Choose exactly one candidate_id."},
            {"role": "user", "content": json.dumps(prompt, ensure_ascii=False)},
        ]
        if image_paths:
            content = [{"type": "text", "text": json.dumps(prompt, ensure_ascii=False)}]
            for path in image_paths:
                encoded = base64.b64encode(path.read_bytes()).decode("ascii")
                content.append({"type": "image_url", "image_url": {"url": "data:image/png;base64," + encoded}})
            messages[1]["content"] = content
        request_body = {
            "model": self.config.model,
            "messages": messages,
            "reasoning_effort": self.config.reasoning_effort,
        }
        route = "/chat/completions"
        if self.config.api_style == "responses":
            route = "/responses"
            if image_paths:
                messages[1]["content"] = [
                    {"type": "input_text", "text": part["text"]} if part["type"] == "text" else
                    {"type": "input_image", "image_url": part["image_url"]["url"]}
                    for part in messages[1]["content"]]
            request_body = {"model": self.config.model, "input": messages,
                            "reasoning": {"effort": self.config.reasoning_effort}, "store": False}
        elif self.config.api_style != "chat":
            raise AgentAPIError("GPT6_ASTRA_API_STYLE must be chat or responses")
        url = self.config.chat_url or (self.config.base_url.rstrip("/") + route)
        body = json.dumps(request_body).encode("utf-8")
        req = urllib.request.Request(
            url,
            data=body,
            headers={"Content-Type": "application/json", "Authorization": f"Bearer {self.config.api_key}",
                     "User-Agent": "active-reconstruction-agent/0.1"},
            method="POST",
        )
        try:
            self.last_diagnostic['transport_attempts']=[]
            for attempt in service_attempts():
                diagnostic={'attempt':attempt+1}
                self.last_diagnostic['transport_attempts'].append(diagnostic)
                try:
                    from runtime.request_budget import request_json
                    output=self.audit_path.parent if self.audit_path else Path.cwd()
                    payload=request_json(output,'preflight_or_candidate_policy',url,request_body,dict(req.header_items()),self.config.timeout_s)
                    if self.config.api_style=='responses':payload=normalize_response(payload)
                    diagnostic['status']='received'
                    break
                except Exception as exc:
                    diagnostic.update(status='service_failed',error_type=type(exc).__name__)
                    if isinstance(exc,ResponseServiceError):diagnostic.update(exc.diagnostic())
                    if not is_transient_service_error(exc) or service_retry_exhausted(attempt):raise
                    wait_for_service_retry(exc,attempt)
            self.last_response_model = payload.get("model")
            if self.config.api_style == "responses":
                text = "".join(part.get("text", "") for item in payload.get("output", [])
                               if item.get("type") == "message" for part in item.get("content", [])
                               if part.get("type") == "output_text")
            else:
                text = payload["choices"][0]["message"]["content"]
            if isinstance(text, list):
                text = "".join(part.get("text", "") for part in text if isinstance(part, dict))
            # Accept strict JSON as well as the common ```json ... ``` wrapper.
            cleaned = str(text).strip()
            if cleaned.startswith("```"):
                cleaned = cleaned.split("\n", 1)[1] if "\n" in cleaned else cleaned
                cleaned = cleaned.rsplit("```", 1)[0].strip()
            start, end = cleaned.find("{"), cleaned.rfind("}")
            result = json.loads(cleaned[start:end + 1] if start >= 0 and end >= start else cleaned)
            chosen = next((c for c in candidates if c.get("candidate_id") == result.get("candidate_id")), None)
            if chosen is None:
                raise ValueError("Invalid candidate id")
            self.successes += 1
            return self._record({**chosen,'selection_reason':str(result.get('reason',''))}, "astra_api")
        except (urllib.error.URLError, TimeoutError, KeyError, IndexError, TypeError, ValueError, AttributeError) as exc:
            self.last_error = type(exc).__name__
            if isinstance(exc, urllib.error.HTTPError):
                self.last_error += f"_{exc.code}"
                self.last_diagnostic = classify_http_error(exc)
            if isinstance(exc,ResponseServiceError):self.last_diagnostic.update(exc.diagnostic())
            self.failures += 1
            self._record({"tool": "stop", "candidate_id": None}, "api_failure_stop")
            raise AgentAPIError(self.last_error) from None
