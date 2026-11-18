"""Collect terminal evidence and actual API usage without promoting partial runs."""
from _bootstrap import ROOT
import argparse
import csv
import hashlib
import json
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path


def read(path):
    return json.loads(path.read_text()) if path.exists() else {}


def account_usage(folder):
    path=folder/'harness/turns.jsonl'
    if not path.exists():return None
    rows=[json.loads(line) for line in path.read_text().splitlines()]
    rows=[r for r in rows if r.get('authentication')=='chatgpt']
    if not rows:return None
    reported=[r['usage'] for r in rows if r.get('usage') is not None]
    return dict(authentication='chatgpt',CLI_decisions=len(rows),provider_requests=None,
        decisions_without_reported_usage=sum(r.get('usage') is None for r in rows),
        reported_input_tokens=sum(r.get('input_tokens',0) for r in reported),
        reported_output_tokens=sum(r.get('output_tokens',0) for r in reported),
        scope='Saved CLI aggregates only. Tool handoff may interrupt terminal usage; missing usage is unknown, not zero.')


def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--root',type=Path,required=True)
    a=p.parse_args();root=a.root.resolve()
    ledger=read(ROOT/'outputs/_control/api_budget.json')
    usage={}
    for row in ledger.get('requests',[]):
        scope=Path(row.get('scope_output') or '/').resolve()
        if not scope.is_relative_to(root):continue
        relative=scope.relative_to(root)
        if not relative.parts:continue
        name=relative.parts[0]
        counts=usage.setdefault(name,dict(requests=0,reported_tokens=0,unreported_requests=0,ledger_in_flight=0))
        counts['requests']+=1;counts['reported_tokens']+=row.get('reported_tokens') or 0
        counts['unreported_requests']+=row.get('reported_tokens') is None
        counts['ledger_in_flight']+=row.get('status')=='in_flight'
    runs=[]
    for status_file in sorted(root.glob('*/status.json')):
        folder=status_file.parent;status=read(status_file);meta=read(folder/'metadata.json')
        manifest=read(folder/'source_manifest.json');exit_record=read(folder/'robot_exit.json')
        audit=read(folder/'evaluation/workflow_audit.json');geometry=read(folder/'evaluation/final_asset.json')
        failure_analysis=read(folder/'failure_analysis.json')
        if not geometry:geometry=read(folder/'evaluation/final_asset_verified_inputs.json')
        terminal=bool(exit_record.get('process_wait_completed'))
        memory=folder/'harness/memory/retrieved_experiences.json'
        row=dict(run=folder.name,state=status.get('state'),terminal_process_recorded=terminal,
                 artifact_role=meta.get('artifact_role',manifest.get('artifact_role','full_robot_episode')),
                 physical_fixture_valid=read(folder/'evaluation/acquisition_fixture_diagnostic.json').get('physical_fixture_valid'),
                 model=manifest.get('model'),controller=manifest.get('policy'),
                 authentication=manifest.get('authentication'),account_usage=account_usage(folder),
                 decisions=meta.get('agent_calls'),captures=meta.get('captured_sensor_views'),
                 corrections=meta.get('corrective_rounds'),stop_reason=meta.get('stop_reason'),
                 workflow_verified=audit.get('protocol_verified') if terminal else None,
                 dual_camera_fusion_verified=audit.get('dual_camera_fusion_verified') if terminal else None,
                 failed_checks=audit.get('failure_reasons'),wall_time_s=exit_record.get('wall_time_s'),
                 failure_analysis=failure_analysis or None,
                 aligned_distance_mm=geometry.get('rigid_aligned_shape',{}).get('symmetric_distance_mm',{}).get('mean'),
                 full_asset_accepted=None,initial_condition=manifest.get('initial_condition'),
                 retrieved_experiences_sha256=hashlib.sha256(memory.read_bytes()).hexdigest() if memory.exists() else None,
                 api_usage=usage.get(folder.name))
        runs.append(row)
    running=[r['run'] for r in runs if r['state']=='running']
    startup_failures=[dict(run=f.parent.name,**read(f)) for f in sorted(root.glob('*/startup_failure.json'))]
    accounts={r['run']:r['account_usage'] for r in runs if r['account_usage'] is not None}
    costs=dict(updated_at=datetime.now(timezone.utc).isoformat(),partial=bool(running),running_robot_episodes=running,
               by_run=usage,effective_model_policies=ledger.get('model_policies'),
               account_usage_by_run=accounts,
               scope='Actual API ledger, not currency or current-chat usage. Reported-token totals exclude unknown usage. A ledger in_flight row may remain unresolved after a process exits; it is not proof that a run is still active.')
    (root/'current_costs.json').write_text(json.dumps(costs,indent=2)+'\n')
    (root/'RUNS.json').write_text(json.dumps(dict(scope='Development trials, including failures and interruptions; not a formal paired benchmark',runs=runs,launcher_failures_before_simulator=startup_failures),indent=2)+'\n')
    columns=['run','state','terminal_process_recorded','artifact_role','physical_fixture_valid','model','controller','decisions','captures','corrections',
             'workflow_verified','dual_camera_fusion_verified','aligned_distance_mm','wall_time_s','stop_reason']
    with (root/'RUNS.csv').open('w',newline='') as stream:
        writer=csv.DictWriter(stream,fieldnames=columns);writer.writeheader()
        for row in runs:writer.writerow({k:json.dumps(row[k]) if isinstance(row[k],dict) else row[k] for k in columns})
    print(json.dumps(dict(runs=len(runs),running=running,statuses=dict(Counter(r['state'] for r in runs)),
                         API_requests=sum(v['requests'] for v in usage.values()),API_reported_tokens=sum(v['reported_tokens'] for v in usage.values()),
                         account_CLI_decisions=sum(v['CLI_decisions'] for v in accounts.values()),
                         account_decisions_without_reported_usage=sum(v['decisions_without_reported_usage'] for v in accounts.values()),
                         account_provider_requests=None if accounts else 0)))


if __name__=='__main__':main()
