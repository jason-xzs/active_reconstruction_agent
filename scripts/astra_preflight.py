"""Validate authenticated model decisions before any simulator movement."""
from __future__ import annotations

from _bootstrap import ROOT

from datetime import datetime, timezone
import json
import os
from pathlib import Path
import re
import sys
import urllib.error
import urllib.request

from policy.agent_gateway import AgentConfig, AgentAPIError, AstraAgent, classify_http_error
from runtime.request_budget import BudgetExceeded


def check(job: Path) -> int:
    config = AgentConfig.from_env('action')
    report = {"checked_at": datetime.now(timezone.utc).isoformat(), "state": "checking",
              "model": config.model, "reasoning_effort": config.reasoning_effort,
              "api_style": config.api_style}

    def save():
        temp = job / "preflight.tmp"
        temp.write_text(json.dumps(report, indent=2) + "\n")
        temp.replace(job / "preflight.json")

    save()
    # The model list is advisory: some compatible providers omit this route.
    # AI2RobCoWork's Codex model-discovery route requires client_version and is
    # not needed for proving an actual inference response. Make it opt-in.
    if config.base_url and config.api_key and os.getenv("GPT6_ASTRA_CHECK_MODELS") == "1":
        req = urllib.request.Request(config.base_url.rstrip("/") + "/models",
                                     headers={"Authorization": f"Bearer {config.api_key}"})
        try:
            with urllib.request.urlopen(req, timeout=min(config.timeout_s, 20)) as response:
                payload = json.load(response)
            ids = [entry.get("id", "") for entry in payload.get("data", [])]
            report["requested_model_listed"] = config.model in ids
            report["astra_model_ids"] = [name for name in ids if isinstance(name, str)
                                         and re.fullmatch(r"gpt-6-astra[-a-z0-9._]*", name)]
        except urllib.error.HTTPError as exc:
            report["models_diagnostic"] = classify_http_error(exc)
        except (OSError, ValueError, KeyError, TypeError, AttributeError) as exc:
            report["models_error_type"] = type(exc).__name__
    try:
        agent = AstraAgent(config, audit_path=job / "preflight_api.jsonl")
        agent.choose_action({"phase": "preflight", "purpose": "Validate schema before starting Isaac Sim"},
                            [{"candidate_id": "preflight_ok", "tool": "confirm_ready"}])
    except BudgetExceeded:
        report.update(state='budget_exhausted',error_type='BudgetExceeded')
        save();return 3
    except AgentAPIError as exc:
        report.update(state="waiting_retry", error_type=str(exc))
        save()
        print("[preflight] failed; simulator has NOT started. Key remains only in worker memory.", flush=True)
        return 1
    report.update(state="passed", response_model=agent.last_response_model)
    save()
    print(f"[preflight] valid response: requested={config.model}, returned={agent.last_response_model}; starting workload.", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(check(Path(sys.argv[1])))
