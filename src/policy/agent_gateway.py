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
import numpy as np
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
        from policy.candidate_context import candidate_context
        compact_observation,compact_candidates=candidate_context(observation,candidates)
        prompt = {
            "task": "Actively reconstruct the held object with two Franka arms.",
            "observation": compact_observation,
            "candidates": compact_candidates,
            "output_schema": {"tool": "string", "candidate_id": "string", "reason": "string"},
        }
        messages = [
            {"role": "system", "content": "Return JSON only. Choose exactly one candidate_id from the CURRENT supplied candidates. A historical, rejected, or unavailable action is not a candidate."},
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
        candidate_ids=[c.get('candidate_id') for c in candidates]
        if (any(not isinstance(x,str) or not x for x in candidate_ids)
                or len(set(candidate_ids))!=len(candidate_ids)):
            raise AgentAPIError('Candidate catalog requires unique nonempty string IDs')
        schema=dict(type='object',properties=dict(candidate_id=dict(type='string',enum=candidate_ids),
            reason=dict(type='string')),required=['candidate_id','reason'],additionalProperties=False)
        route = "/chat/completions"
        if self.config.api_style == "responses":
            route = "/responses"
            if image_paths:
                messages[1]["content"] = [
                    {"type": "input_text", "text": part["text"]} if part["type"] == "text" else
                    {"type": "input_image", "image_url": part["image_url"]["url"]}
                    for part in messages[1]["content"]]
            request_body = {"model": self.config.model, "input": messages,
                            "reasoning": {"effort": self.config.reasoning_effort}, "store": False,
                            "text":{"format":{"type":"json_schema","name":"candidate_selection","strict":True,"schema":schema}}}
        elif self.config.api_style != "chat":
            raise AgentAPIError("GPT6_ASTRA_API_STYLE must be chat or responses")
        else:
            request_body['response_format']={'type':'json_schema','json_schema':dict(name='candidate_selection',strict=True,schema=schema)}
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
            self.last_diagnostic['validation_stage']='transport'
            self.last_diagnostic['transport_attempts']=[]
            for attempt in service_attempts():
                diagnostic={'attempt':attempt+1}
                self.last_diagnostic['transport_attempts'].append(diagnostic)
                try:
                    from runtime.request_budget import request_json
                    output=self.audit_path.parent if self.audit_path else Path.cwd()
                    payload=request_json(output,'preflight_or_candidate_policy',url,request_body,dict(req.header_items()),self.config.timeout_s)
                    self.last_diagnostic['validation_stage']='response_envelope'
                    if self.config.api_style=='responses':payload=normalize_response(payload)
                    diagnostic['status']='received'
                    break
                except Exception as exc:
                    diagnostic.update(status='service_failed',error_type=type(exc).__name__)
                    if isinstance(exc,ResponseServiceError):diagnostic.update(exc.diagnostic())
                    if not is_transient_service_error(exc) or service_retry_exhausted(attempt):raise
                    wait_for_service_retry(exc,attempt)
            self.last_response_model = payload.get("model")
            self.last_diagnostic['validation_stage']='message_text'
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
            import hashlib
            self.last_diagnostic.update(validation_stage='selection_json',response_text_sha256=hashlib.sha256(cleaned.encode()).hexdigest(),response_text_characters=len(cleaned))
            result = json.loads(cleaned[start:end + 1] if start >= 0 and end >= start else cleaned)
            self.last_diagnostic['validation_stage']='current_candidate_membership'
            if not isinstance(result,dict):raise ValueError('Candidate selection must be an object')
            self.last_diagnostic['returned_candidate_id']=str(result.get('candidate_id'))[:128]
            chosen = next((c for c in candidates if c.get("candidate_id") == result.get("candidate_id")), None)
            if chosen is None:
                raise ValueError("Invalid candidate id")
            self.successes += 1
            self.last_diagnostic['validation_stage']='accepted_current_candidate'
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

    def act(self, observation: dict[str, Any],
            image_paths: list[Path] | None = None) -> dict[str, Any]:
        """Select one checked camera action for the direct-agent runner.

        ``direct-agent`` deliberately has a separate grasp path: grasping is a
        Cartesian action returned by :meth:`choose_direct_grasp`, without a
        local candidate catalog.  Camera motion still needs the measured
        reachability and registration gates used by the executor.  This
        adapter therefore builds a small *current* view catalog from the
        measured state and delegates only the choice to the model.  It keeps
        the old simulation call site compatible without silently turning a
        rejected or historical pose into an executable action.
        """
        phase = observation.get('phase')
        candidates: list[dict[str, Any]] = []
        if phase == 'explore':
            feasible = ((observation.get('model_guided_reachable_views') or {})
                        .get('feasible_requests') or [])
            for index, request in enumerate(feasible):
                if not isinstance(request, dict):
                    continue
                candidate = dict(request)
                candidate.update(candidate_id=f'direct_view_{index}',
                                 tool='observe_object',
                                 reason=str(request.get('reason') or
                                           'Choose this currently checked view.'))
                candidates.append(candidate)
        else:
            # Bootstrap and parking happen before the held-object view catalog
            # exists.  These are deliberately broad, overlapping poses; the
            # executor performs the definitive IK/path and RGB registration
            # checks before accepting any of them.
            grids = {
                'bootstrap': [(0.0, 40.0, .33), (45.0, 20.0, .40),
                              (-45.0, 20.0, .40), (80.0, 20.0, .36)],
                'park_observer': [(45.0, 20.0, .40), (-45.0, 20.0, .40),
                                  (60.0, 15.0, .38), (-60.0, 15.0, .38)],
                'inspect_grasp': [(50.0, 20.0, .40), (-50.0, 20.0, .40),
                                  (75.0, 15.0, .38), (-75.0, 15.0, .38)],
            }
            for index, (azimuth, elevation, distance) in enumerate(grids.get(phase, [])):
                candidates.append({
                    'candidate_id': f'direct_{phase}_view_{index}',
                    'tool': 'observe_object',
                    'azimuth_deg': azimuth,
                    'elevation_deg': elevation,
                    'distance_m': distance,
                    'reason': 'Choose a checked overlapping camera view before execution.',
                    'target_region': 'any',
                })
        # A failed camera request is explicit measured feedback.  Remove the
        # exact pose before asking the model again; otherwise a strict model
        # chooser can legally return the same candidate forever because the
        # catalog is rebuilt with fresh IDs on every retry.
        failed = (observation.get('motion_feedback') or {}).get('failed_request') or {}
        prior = observation.get('previous_views') or []
        def same_pose(candidate: dict[str, Any], other: dict[str, Any]) -> bool:
            try:
                return (abs(float(candidate['azimuth_deg']) - float(other['azimuth_deg'])) < 1e-6 and
                        abs(float(candidate['elevation_deg']) - float(other['elevation_deg'])) < 1e-6 and
                        abs(float(candidate['distance_m']) - float(other['distance_m'])) < 1e-6)
            except (KeyError, TypeError, ValueError):
                return False
        if failed:
            candidates = [c for c in candidates if not same_pose(c, failed)]
        if phase == 'explore' and prior:
            # Exact repeats never add registration evidence.  Keep near-by
            # poses available because they can provide a useful bridge.
            recent = [p for p in prior[-3:] if isinstance(p, dict)]
            candidates = [c for c in candidates if not any(same_pose(c, p) for p in recent)]
        if not candidates:
            raise AgentAPIError(f'No current camera candidates for phase {phase!r}')
        return self.choose_action(observation, candidates, image_paths=image_paths)

    def choose_direct_grasp(self, observation: dict[str, Any],
                            image_paths: list[Path] | None = None) -> dict[str, Any]:
        """Ask the model for a grasp action without a locally generated candidate list.

        The model sees the calibrated RGB-D packet and robot state supplied by
        ``observation``.  It returns Cartesian approach/contact poses; the
        caller still performs finite-value, workspace, IK, collision and
        measured-contact checks before executing them.  This is intentionally a
        separate method so candidate-selection results cannot be mislabeled as
        direct Agent actions.
        """
        self.last_error = None
        self.last_diagnostic = {}
        self.last_image_count = len(image_paths or [])
        self.last_response_model = None
        if not self.enabled:
            raise AgentAPIError('Direct Agent grasp requires an enabled API')
        self.calls += 1
        if self.audit_path is not None:
            import hashlib
            sources=[dict(path=str(path),sha256=hashlib.sha256(path.read_bytes()).hexdigest())
                     for path in image_paths or []]
            with self.audit_path.with_name('direct_action_inputs.jsonl').open('a') as stream:
                stream.write(json.dumps(dict(attempt=self.calls,phase=observation.get('phase'),
                    observation=observation,images=sources,GT_input=False,
                    scope='Direct Cartesian action input; no candidate geometry or credentials.'),
                    ensure_ascii=False)+'\n')
        prompt={
            'task':'Directly grasp the isolated object from the CURRENT calibrated RGB-D image.',
            'observation':observation,
            'constraints':[
                'Return a Cartesian world-frame approach and contact pose, not a candidate id.',
                'Approach must be above contact by at least 2 cm and keep the vertical approach.',
                'Use only the supplied camera calibration, depth evidence and robot state.',
                'Do not invent a hidden object pose or use simulator ground truth.',
            ],
            'output_schema':{'tool':'grasp_object','approach_position_world':[0,0,0],
                'contact_position_world':[0,0,0],'hand_quaternion_wxyz':[1,0,0,0],
                'close_gripper':True,'reason':'string'},
        }
        schema=dict(type='object',properties={
            'tool':dict(type='string',enum=['grasp_object']),
            'approach_position_world':dict(type='array',items=dict(type='number')),
            'contact_position_world':dict(type='array',items=dict(type='number')),
            'hand_quaternion_wxyz':dict(type='array',items=dict(type='number')),
            'close_gripper':dict(type='boolean'),
            'reason':dict(type='string')},
            required=['tool','approach_position_world','contact_position_world',
                      'hand_quaternion_wxyz','close_gripper','reason'],additionalProperties=False)
        content=[{'type':'input_text','text':json.dumps(prompt,ensure_ascii=False)}]
        for path in image_paths or []:
            content.append({'type':'input_image','image_url':'data:image/png;base64_'+
                            base64.b64encode(path.read_bytes()).decode('ascii')})
        # The Responses image URL uses the data URL form.  Keep this assembly
        # separate from candidate selection so a malformed direct request is
        # caught before transport and never reaches execution.
        for part in content:
            if part.get('type')=='input_image':
                part['image_url']='data:image/png;base64,'+part['image_url'].split('base64_',1)[1]
        body={'model':self.config.model,'input':[{'role':'user','content':content}],
              'reasoning':{'effort':self.config.reasoning_effort},'store':False,
              'text':{'format':{'type':'json_schema','name':'direct_grasp_action',
                                'strict':True,'schema':schema}}}
        url=self.config.chat_url or (self.config.base_url.rstrip('/')+'/responses')
        req=urllib.request.Request(url,data=json.dumps(body).encode('utf-8'),
            headers={'Content-Type':'application/json','Authorization':'Bearer '+self.config.api_key,
                     'User-Agent':'active-reconstruction-agent/0.1'},method='POST')
        try:
            from runtime.request_budget import request_json
            # A direct Cartesian action has no local candidate to fall back
            # to.  Retry one transient transport failure, but keep this
            # explicitly bounded so a broken gateway cannot turn a physical
            # episode into an unbounded paid loop.  Each retry is reserved in
            # the shared ledger and therefore remains auditable.
            retry_limit = int(os.getenv('AGENT_DIRECT_RETRY_ATTEMPTS', '2'))
            if retry_limit < 1:
                raise ValueError('AGENT_DIRECT_RETRY_ATTEMPTS must be positive')
            transport_attempts=[]
            payload=None
            for transport_attempt in range(retry_limit):
                try:
                    payload=request_json(self.audit_path.parent if self.audit_path else Path.cwd(),
                        'direct_grasp_policy',url,body,dict(req.header_items()),self.config.timeout_s)
                    transport_attempts.append({'attempt':transport_attempt+1,'status':'received'})
                    break
                except Exception as transport_error:
                    transport_attempts.append({'attempt':transport_attempt+1,
                        'status':'failed','error_type':type(transport_error).__name__})
                    if (not is_transient_service_error(transport_error)
                            or transport_attempt+1 >= retry_limit):
                        raise
                    wait_for_service_retry(transport_error,transport_attempt)
            self.last_diagnostic['transport_attempts']=transport_attempts
            if self.config.api_style=='responses':payload=normalize_response(payload)
            self.last_response_model=payload.get('model')
            text=payload.get('output_text','') if isinstance(payload.get('output_text',''),str) else ''
            text=text or ''.join(part.get('text','') for item in payload.get('output',[])
                         if item.get('type')=='message' for part in item.get('content',[])
                         if part.get('type')=='output_text')
            self.last_diagnostic.update(validation_stage='direct_action_json',response_text_characters=len(text))
            if not text:raise ValueError('Direct response contains no output text')
            result=json.loads(text[text.find('{'):text.rfind('}')+1])
            if not isinstance(result,dict) or result.get('tool')!='grasp_object':raise ValueError('Invalid direct grasp tool')
            p=np.asarray(result.get('approach_position_world'),dtype=float)
            c=np.asarray(result.get('contact_position_world'),dtype=float)
            q=np.asarray(result.get('hand_quaternion_wxyz'),dtype=float)
            if p.shape!=(3,) or c.shape!=(3,) or q.shape!=(4,) or not np.isfinite(np.r_[p,c,q]).all():
                raise ValueError('Direct grasp pose must contain finite 3D vectors')
            # Keep this a broad table-workspace sanity check.  Exact arm reach,
            # table clearance and contact validity belong to the executor's IK
            # and sensor gates below; rejecting a plausible direct action here
            # would turn the route back into a hidden local candidate filter.
            if np.any(np.abs(p[:2])>.55) or np.any(np.abs(c[:2])>.55) or not (.70<c[2]<1.3) or not (.72<p[2]<1.4):
                raise ValueError('Direct grasp pose is outside the calibrated workspace')
            if p[2] < c[2]+.02:raise ValueError('Direct grasp approach must be above contact')
            if abs(np.linalg.norm(q)-1)>.05:raise ValueError('Direct grasp quaternion is not unit length')
            self.successes+=1
            self.last_diagnostic={'validation_stage':'accepted_direct_action'}
            return self._record({**result,'selection_reason':str(result.get('reason',''))},'astra_direct_api')
        except Exception as exc:
            self.last_error=type(exc).__name__
            self.last_diagnostic['validation_reason']=str(exc)[:160]
            self.failures+=1
            self._record({'tool':'stop','candidate_id':None},'api_failure_stop')
            if isinstance(exc,AgentAPIError):raise
            raise AgentAPIError(self.last_error) from None
