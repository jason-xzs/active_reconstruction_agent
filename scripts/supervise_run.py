"""Watch a submitted job and audit execution/API evidence without credentials."""
from __future__ import annotations

from _bootstrap import ROOT

import argparse
from datetime import datetime, timezone
import json
import os
from pathlib import Path
import subprocess
import sys
import time

from background_job import process_identity
from evaluation.capture_audit import audit_capture_groups


def read_json(path: Path) -> dict:
    return json.loads(path.read_text())


def audit(job: Path, state: dict) -> dict:
    if (job/'metadata.json').exists() and read_json(job/'metadata.json').get('framework')=='Procedura':
        meta=read_json(job/'metadata.json')
        events=[json.loads(line) for line in (job/'procedura_api.jsonl').read_text().splitlines()] if (job/'procedura_api.jsonl').exists() else []
        required=('final.scad','final.obj','final_painted.obj','final_painted.mtl','mesh.ply','metric_conversion.json')
        missing=[name for name in required if not (job/name).is_file() or not (job/name).stat().st_size]
        valid=[e for e in events if e.get('status')=='completed']
        return {'framework':'Procedura','job_state':state['state'],'robot_reexecuted':False,
            'execution_and_api_checks_passed':bool(state['state']=='completed' and meta.get('episode_status')=='completed' and valid and not missing),
            'api_transport_attempts':len(events),'completed_api_responses':len(valid),'missing_artifacts':missing,
            'paint_phase':meta.get('paint_phase'),'appearance_status':meta.get('appearance_status'),
            'quality_passed':None,'note':'Independent asset generation; quality requires offline metrics and visual review.'}
    if (job / "metadata.json").exists() and read_json(job / "metadata.json").get("framework") == "VIGA":
        meta = read_json(job / "metadata.json")
        events = [json.loads(line) for line in (job / "viga_api.jsonl").read_text().splitlines()] if (job / "viga_api.jsonl").exists() else []
        required = ("mesh.obj", "mesh.ply", "scene.blend", "comparison.png", "iterations.mp4", "metrics.json",
                    "verifications.json")
        missing = [name for name in required if not (job / name).exists()]
        passed = (state["state"] == "completed" and meta.get("episode_status") == "completed"
                  and events and all(row.get("status") == "valid_tool_call" for row in events)
                  and meta.get("verified_executions", 0) > 0 and not missing)
        return {"framework": "VIGA", "execution_and_api_checks_passed": bool(passed),
                "job_state": state["state"], "api_calls": len(events), "missing_artifacts": missing,
                "robot_reexecuted": False, "quality_passed": None,
                "note": "Framework execution and API checks do not establish reconstruction quality.",
                "metrics": meta.get("metrics"), "input_protocol": meta.get("input_protocol")}
    runs = [job / "metadata.json"] if (job / "metadata.json").exists() else []
    report = {"checked_at": datetime.now(timezone.utc).isoformat(),
              "job_state": state["state"], "exit_code": state.get("exit_code"),
              "process_completed": state["state"] == "completed" and state.get("exit_code") == 0,
              "runs": []}
    if (job / "preflight.json").exists():
        report["preflight"] = read_json(job / "preflight.json")
    report["partial_runs"] = []
    for event_file in job.glob("agent_api.jsonl"):
        if not (event_file.parent / "metadata.json").exists():
            events = []
            for line in event_file.read_text().splitlines():
                try:
                    events.append(json.loads(line))
                except json.JSONDecodeError:
                    continue
            report["partial_runs"].append({"output": str(event_file.parent),
                                          "last_api_event": events[-1] if events else None,
                                          "incomplete": True})
    for metadata in runs:
        run = metadata.parent
        meta = read_json(metadata)
        metrics = read_json(run / "metrics.json") if (run / "metrics.json").exists() else None
        required = ("actions.json", "agent_api.jsonl", "observations.jsonl", "safety.jsonl",
                    "comparison.png", "rollout.mp4", "mesh.obj", "mesh.ply", "gt_mesh.ply", "metrics.json")
        missing = [name for name in required if not (run / name).is_file() or not (run / name).stat().st_size]
        successes = meta.get("agent_api_successes", 0)
        attempts = meta.get("agent_calls", 0)
        decisions=[json.loads(line) for line in (run/'policy_execution.jsonl').read_text().splitlines()] if (run/'policy_execution.jsonl').exists() else []
        api_confirmed = attempts > 0 and meta.get("agent_fallbacks", 0) == 0 and (
            bool(decisions) and all(row['action'].get('policy_source')=='code_as_policies_astra' for row in decisions)
            if meta.get('framework')=='Code as Policies official LMP/LMPFGen' else successes==attempts)
        frame_counts = {camera: len(list((run / 'frames' / camera).glob('*.png'))) for camera in ('top', 'wrist', 'rollout')}
        sensor_only=meta.get('oracle_object_pose_in_observations') is False
        capture_audit = None
        if sensor_only:
            observations=[json.loads(l) for l in (run/'observations.jsonl').read_text().splitlines() if l.strip()]
            frame_counts={camera:sum(r['camera']==camera for r in observations) for camera in ('top','wrist_left','wrist_right')}
            frame_counts['wrist']=frame_counts['wrist_right']
            capture_audit = audit_capture_groups(observations, read_json(run/'actions.json'), meta)
        report["runs"].append({"output": str(run), "missing_artifacts": missing,
                               "capture_counts": frame_counts, "captures_reported": meta.get("captures"),
                               "capture_accounting": capture_audit,
                               "api_attempts": attempts, "api_valid_responses": successes,
                               "api_failures": meta.get("agent_api_failures"), "fallbacks": meta.get("agent_fallbacks"),
                               "all_actions_from_api": api_confirmed,
                               "grasp_success_reported": meta.get("grasp_success"),
                               "assisted_fixed_joint": meta.get("contact_grasp_joint_created"),
                               "oracle_attachment": meta.get("oracle_attachment"), "metrics": metrics,
                               "agent_rgb_inputs": meta.get("agent_rgb_inputs", False),
                               "limits": (["API input contains state/candidates, not RGB images"] if not meta.get("agent_rgb_inputs") else []) +
                                         (["A fixed grasp joint is not evidence of friction-only grasping"] if meta.get('contact_grasp_joint_created') else []) +
                                         ([] if meta.get('wrist_camera_mount','').startswith('rigid_') else ["Legacy virtual wrist-camera orientation"]) +
                                         (['Object pose is a visual estimate / visually validated hand prior; segmentation is predicted from RGB. This does not establish geometric accuracy.'] if sensor_only else ['Legacy result: simulator object pose calibration and semantic masks were used.'])})
    report["execution_and_api_checks_passed"] = bool(
        report["process_completed"] and report["runs"]
        and all(not run["missing_artifacts"] and run["all_actions_from_api"]
                and (run['capture_accounting']['passed'] if run['capture_accounting'] is not None else
                     bool(run["captures_reported"] and run["capture_counts"]["top"] == run["captures_reported"]
                          and run["capture_counts"]["wrist"] == run["captures_reported"]))
                for run in report["runs"]))
    return report


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--job", type=Path, required=True)
    args = parser.parse_args()
    job = args.job.resolve()
    previous = None
    previous_preflight = None
    seen_events = {}
    while True:
        state = read_json(job / "status.json")
        if state["state"] in ("running", "waiting_key") and process_identity(state["pid"]) != state["process_start"]:
            state["state"] = "interrupted"
        if state["state"] != previous:
            print(f"[supervisor] state={state['state']}", flush=True)
            previous = state["state"]
        if (job / "preflight.json").exists():
            preflight = read_json(job / "preflight.json")
            if preflight != previous_preflight:
                print("[supervisor] preflight=" + json.dumps(preflight), flush=True)
                previous_preflight = preflight
        for path in [p for name in ("agent_api.jsonl", "viga_api.jsonl", "procedura_api.jsonl") for p in job.glob(name)]:
            lines = path.read_text().splitlines()
            for line in lines[seen_events.get(str(path), 0):]:
                try:
                    event = json.loads(line)
                except json.JSONDecodeError:
                    break  # writer may not have finished the last line
                print(f"[supervisor] role={event.get('role', 'policy')} call={event.get('call')} status={event.get('status')} "
                      f"API attempts={event.get('attempts')} valid={event.get('successes')} "
                      f"failures={event.get('failures')} fallback={event.get('fallbacks')} "
                      f"error={event.get('error_type')}", flush=True)
                seen_events[str(path)] = seen_events.get(str(path), 0) + 1
        if state["state"] in ("completed", "failed", "stopped", "interrupted"):
            report = audit(job, state)
            (job / "supervision_report.json").write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n")
            print(f"[supervisor] checks_passed={report['execution_and_api_checks_passed']} "
                  f"report={job / 'supervision_report.json'}", flush=True)
            # Numerical/source audits are part of the reusable workflow, not
            # an external overnight watcher. Run the episode's frozen auditor
            # when available; none of these outputs feed the online policy.
            if (job/'vision').is_dir():
                manifest=read_json(job/'source_manifest.json') if (job/'source_manifest.json').exists() else {}
                code_root=Path(manifest.get('execution_code_root',ROOT))
                auditor=code_root/'scripts/final_quality_audit.py'
                if auditor.exists():
                    python=os.getenv('VIGA_PYTHON',sys.executable)
                    with (job/'quality_audit.log').open('w') as log:
                        result=subprocess.run([python,str(auditor),'--run',str(job)],stdout=log,stderr=log)
                    print(f'[supervisor] offline_audits_exit_code={result.returncode}',flush=True)
            # Keep the single results entry accurate when a standalone job
            # finishes outside a suite/controller process.
            from summarize_current_results import main as refresh_results
            refresh_results()
            from preflight_runner import retire_execution_copy
            retirement=retire_execution_copy(job)
            (job/'source_retirement.json').write_text(json.dumps(retirement,indent=2)+'\n')
            print(f'[supervisor] source_retired={retirement.get("retired",False)}',flush=True)
            return
        time.sleep(3)


if __name__ == "__main__":
    main()
