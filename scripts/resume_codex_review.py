"""Bounded Codex post-capture continuation; explicitly not a new robot episode."""
from _bootstrap import ROOT
import argparse
import hashlib
import json
import os
from pathlib import Path
import shutil


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--run',type=Path,required=True)
    p.add_argument('--output',type=Path,required=True)
    p.add_argument('--appearance-repair',action='store_true',help='Inspect the existing final asset; use at most two evidence-supported edits without rebuilding identical observations')
    p.add_argument('--model',choices=('gpt-6-sol','gpt-5.6-sol','gpt-6-astra'),default='gpt-6-sol')
    p.add_argument('--reasoning',choices=('medium','high','xhigh'),default='medium')
    p.add_argument('--max-requests',type=int,default=0)
    p.add_argument('--max-tokens',type=int,default=0,help='Reported-token stopping threshold, not a provider hard ceiling')
    p.add_argument('--plan-output',type=Path,help='Write the concrete input/model/limit plan only; no API, ledger mutation, or asset edits')
    a=p.parse_args();source=a.run.resolve();out=a.output.resolve()
    if min(a.max_requests,a.max_tokens)<0:p.error('Limits must be nonnegative; 0 disables the local limit')
    if not (source/'robot_exit.json').exists():p.error('Wait for the robot process to end')
    packets=[json.loads(f.read_text()) for f in sorted((source/'harness').glob('turn_*/input.json'))]
    final=next((v for v in reversed(packets) if v['observation']['phase']=='final_review'),None)
    if final is None:p.error('A captured final-review boundary is required; do not invent a completed robot state')
    meta=json.loads((source/'metadata.json').read_text())
    if not meta.get('grasp_success') or meta.get('held_views_accepted',0)<1:p.error('No verified held capture to continue')
    contract=json.loads((source/'harness/memory/robot_configuration.json').read_text())
    previous=json.loads((source/'harness/summary.json').read_text())
    report={'source':str(source),'robot_reexecuted':False,'uninterrupted_episode':False,
        'purpose':'Separately recorded post-capture inspection/repair; original robot episode and outcomes are preserved.',
        'source_observations_sha256':hashlib.sha256((source/'observations.jsonl').read_bytes()).hexdigest(),
        'model':a.model,'reasoning_effort':a.reasoning,'max_requests':a.max_requests or None,
        'reported_token_threshold':a.max_tokens or None,'max_edit_attempts':2 if a.appearance_repair else None,
        'starting_asset':previous.get('latest_asset'),
        'starting_asset_sha256':hashlib.sha256((Path(previous['latest_asset'])/'harness_asset.json').read_bytes()).hexdigest() if previous.get('latest_asset') else None,
        'images':[dict(path=v,sha256=hashlib.sha256(Path(v).read_bytes()).hexdigest()) for v in final['images']],
        'source_files_sha256':{v:hashlib.sha256((ROOT/v).read_bytes()).hexdigest() for v in
            ('scripts/resume_codex_review.py','src/harness/codex_agent.py','src/harness/model_proxy.py',
             'scripts/codex_tools.py','prompts/codex_harness.txt')},
        'full_asset_accepted':False}
    if a.plan_output:
        if a.plan_output.exists():p.error('Preserve previous plans; choose a new file')
        a.plan_output.parent.mkdir(parents=True,exist_ok=True)
        a.plan_output.write_text(json.dumps(dict(report,output=str(out),API_calls=0),indent=2)+'\n')
        print(a.plan_output);return 0
    # Preserve shared/model authorization. A model switch never gets a new ledger.
    from runtime.request_budget import check_available
    check_available(out,model=a.model)
    out.mkdir(parents=True,exist_ok=False)
    os.environ.update(AGENT_MODEL=a.model,AGENT_ACTION_MODEL=a.model,AGENT_REASONING_EFFORT=a.reasoning,
        HARNESS_MAX_REQUESTS=str(a.max_requests),HARNESS_MAX_TOKENS=str(a.max_tokens),
        GPT6_ASTRA_BASE_URL=os.getenv('GPT6_ASTRA_BASE_URL','https://ai2robcowork.site/openai/v1'))
    shutil.copy2(source/'observations.jsonl',out/'observations.jsonl')
    (out/'continuation.json').write_text(json.dumps(report,indent=2))
    from harness.codex_agent import CodexHarnessAgent
    agent=CodexHarnessAgent(out,contract)
    if previous.get('latest_asset'):agent.latest_asset=Path(previous['latest_asset'])
    agent.asset_rounds=int(previous.get('asset_versions',0))
    if a.appearance_repair:
        agent.max_asset_versions=agent.asset_rounds+2
        agent.built_evidence.add((hashlib.sha256((out/'observations.jsonl').read_bytes()).hexdigest(),.001))
    agent.last_review=(previous.get('reviews') or [None])[-1]
    agent.state_provider=lambda:final['snapshot']['measured_state']
    agent.memory.record('postcapture_continuation',report)
    try:
        goal=(
            'The physical episode has ended with new photos acquired AFTER the previous asset build. '
            'This is a separately accounted post-capture continuation, not an uninterrupted task success. '
            'Reconstruct once using the full final observation file, inspect photo/render pairs, record specific residual defects, then finish. '
            'Do not rebuild the same evidence repeatedly. No motion is allowed. A bounded evidence-supported edit is optional; do not invent unseen surfaces.')
        if a.appearance_repair:
            goal=('The robot episode has ended and the current asset already uses its final observations. '
                  'Inspect the actual acquired-photo/render pairs, including the early front view. '
                  'Review visible appearance defects and choose an evidence-supported edit if useful. '
                  'inspect_asset documents available operations. At most two edit attempts; no rebuilding unchanged observations, motion, or invented markings. '
                  'Inspect and review each candidate; finish with specific remaining defects. This separate continuation is not an uninterrupted robot success.')
        action=agent.act({'phase':'final_review','goal':goal},final['images'])
        report.update(status='completed',action=action)
    except Exception as exc:
        from runtime.request_budget import BudgetExceeded
        report.update(status='stopped_at_budget' if isinstance(exc,BudgetExceeded) else 'failed',
                      error_type=type(exc).__name__,error=str(exc)[:400])
    finally:
        agent.close();report['latest_asset']=str(agent.latest_asset) if agent.latest_asset else None
        report['actual_requests']=agent.proxy.requests;report['reported_tokens']=agent.proxy.tokens
        (out/'continuation.json').write_text(json.dumps(report,indent=2))
    print(json.dumps(report));return 0 if report['status']=='completed' else 2


if __name__=='__main__':raise SystemExit(main())
