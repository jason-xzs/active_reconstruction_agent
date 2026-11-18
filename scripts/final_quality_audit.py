"""Finish reproducible offline audits after an episode; never certify quality from completion."""
from _bootstrap import ROOT
import argparse, hashlib, json, os, subprocess, sys
from datetime import datetime, timezone
from pathlib import Path


def audit_finished_run(run):
    run=Path(run).resolve()
    state=json.loads((run/'status.json').read_text())
    if state['state'] not in ('completed','failed','stopped','interrupted'):
        raise ValueError('Wait until the episode has ended before quality auditing')
    report_path=run/'quality_audit_status.json'
    report={'state':'running','episode_state':state['state'],'started_at_utc':datetime.now(timezone.utc).isoformat(),
            'checks':[],'skipped':[],'quality_pass':None,'GT_read_for_generation':False,
            'scope':'Post-episode source, input, API, safety and reconstruction audits. Successful execution of these checks is not an asset-quality or hardware-safety certificate.'}
    report_path.write_text(json.dumps(report,indent=2))
    plan=[]
    def schedule(script,argument,condition,reason):
        if condition:plan.append((script,argument))
        else:report['skipped'].append({'script':script,'reason':reason})
    schedule('audit_source_integrity.py','--run',(run/'source_manifest.json').is_file(),
             'No frozen execution manifest; preserve any historical completion audit rather than compare live edited source')
    schedule('summarize_api_cost.py','--run',True,'')
    schedule('audit_sensor_inputs.py','--source',(run/'vision').is_dir(),'No recorded vision process')
    schedule('audit_physical_safety.py','--run',(run/'safety.jsonl').is_file(),'No robot safety trace')
    schedule('evaluate_lpips.py','--runs',(run/'asset_comparison.png').is_file(),'No completed canonical appearance renders')
    schedule('evaluate_triangle_distance.py','--run',(run/'mesh.ply').is_file() and (run/'gt_mesh.ply').is_file(),
             'Prediction or independent reference mesh unavailable')
    rounds=json.loads((run/'online_metrics.json').read_text()).get('rounds',[]) if (run/'online_metrics.json').is_file() else []
    schedule('plot_quality_curve.py','--run',len(rounds)>1 and state['state'] in ('completed','failed'),
             'Need multiple completed model checkpoints from an ended episode')
    actions=json.loads((run/'actions.json').read_text()) if (run/'actions.json').is_file() else []
    captures=[r for r in actions if r.get('tool')=='capture_verified_view']
    schedule('plot_exploration.py','--run',bool(captures) and all(r.get('achieved_view_evidence') for r in captures)
             and state['state'] in ('completed','failed'),'No complete measured-direction capture trace')
    logs=run/'evaluation/final_audit_logs';logs.mkdir(parents=True,exist_ok=True)
    env={k:v for k,v in os.environ.items() if not any(x in k.upper() for x in ('KEY','TOKEN','SECRET','AUTH'))}
    for script,argument in plan:
        code=ROOT/'scripts'/script
        row={'script':script,'script_sha256':hashlib.sha256(code.read_bytes()).hexdigest()}
        with (logs/(script.removesuffix('.py')+'.log')).open('w') as log:
            try:
                done=subprocess.run([sys.executable,str(code),argument,str(run)],env=env,stdout=log,stderr=log,timeout=1800)
                row['exit_code']=done.returncode
            except subprocess.TimeoutExpired:
                row.update(exit_code=None,error='offline_audit_timeout')
        report['checks'].append(row)
        report_path.write_text(json.dumps(report,indent=2))
        print(json.dumps(row),flush=True)
    from evaluation.quality_review import current_visual_review
    review=current_visual_review(run)
    report['quality_pass']=review['quality_pass']
    report['visual_review_validation']=review
    if 'visual_review' in review:report['visual_review']=review['visual_review']
    report.update(state='completed',checks_passed=all(r.get('exit_code')==0 for r in report['checks']),
                  finished_at_utc=datetime.now(timezone.utc).isoformat(),
                  auditor_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest())
    report_path.write_text(json.dumps(report,indent=2)+'\n')
    return report


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--run',type=Path,required=True)
    args=parser.parse_args();report=audit_finished_run(args.run)
    return 0 if report['checks_passed'] else 2


if __name__=='__main__':raise SystemExit(main())
