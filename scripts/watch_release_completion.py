"""Finish deterministic evaluation and refresh the separate report as existing jobs end."""
from _bootstrap import ROOT
import argparse,datetime,hashlib,json,os,subprocess,sys,time
from pathlib import Path
from runtime.recorded_process import reconciled_state
from runtime.baseline_sources import baseline_case


def read(p,default=None):
    for _ in range(3):
        try:return json.loads(p.read_text()) if p.exists() else default
        except json.JSONDecodeError:time.sleep(.05)
    return default


def main():
    p=argparse.ArgumentParser();p.add_argument('--root',type=Path,required=True);p.add_argument('--report',type=Path,required=True)
    p.add_argument('--additional-usage-root',type=Path,action='append',default=[]);a=p.parse_args()
    root=a.root.resolve();repo=Path(__file__).resolve().parents[1];report=a.report.resolve()
    terminal={'completed','failed','stopped','interrupted'};last_refresh=0;previous=None
    env=dict(os.environ,PYTHONPATH=str(repo/'src')+':'+str(repo/'scripts'),
        LD_LIBRARY_PATH='/share/personal/xiangzishang/omnisugar/envs/isaac/lib',
        XDG_CACHE_HOME='/share/personal/xiangzishang/omnisugar/software/tex-cache',
        FONTCONFIG_FILE=str(repo/'experiments/uncalibrated_loop_v15/report_fontconfig.conf'))
    def run(script,*args):
        with (root/'completion_evaluation.log').open('a') as log:return subprocess.call([sys.executable,str(repo/'scripts'/script),*map(str,args)],env=env,stdout=log,stderr=log)
    objects=read(root/'effective10.json')['objects']
    while True:
        rows=[]
        for obj in objects:
            for method in ['viga','procedura']:
                case=baseline_case(root,obj['object'],method)
                rows.append({'object':obj['object'],'method':method,**read(case/(method+'_status.json'),{})})
        robot=root/'robot_development/mug_retry';robot_state=read(robot/'status.json',{}).get('state')
        if robot_state in terminal and (robot/'robot_exit.json').exists():
            target=robot/'evaluation/final_shape.json';failure=robot/'evaluation/final_shape_failure.json'
            summary=read(robot/'harness/summary.json',{})
            latest=summary.get('latest_asset')
            if latest and not target.exists() and not failure.exists():
                code=run('evaluate_unknown_robot.py','--episode',robot,'--asset',latest,'--output',target)
                if code!=0:failure.write_text(json.dumps(dict(state='evaluation_failed',exit_code=code,does_not_relabel_method_failure=True)))
        for directory in ('mug_retry','bottle_v20'):
            ep=root/'robot_development'/directory
            if (ep/'evaluation/final_shape.json').exists() and not (ep/'evaluation/history.json').exists() and not (ep/'evaluation/history_failure.json').exists():
                code=run('evaluate_robot_asset_history.py','--episode',ep)
                if code!=0:(ep/'evaluation/history_failure.json').write_text(json.dumps(dict(exit_code=code,stage='deterministic_evaluation',not_a_new_model_failure=True)))
        counts={m:sum(r.get('state') in terminal for r in rows if r['method']==m) for m in ['viga','procedura']}
        captures=[read(f,{}) for f in (root/'test50_capture').glob('*/capture_status.json')]
        capture_terminal=sum(x.get('state') in terminal for x in captures)
        review_jobs=read(root/'review_job_continuation.json',{})
        reviews={kind:read(Path(review_jobs[kind])/'status.json' if kind in review_jobs else root/(kind+'_completed_execution/status.json'),{}).get('state') for kind in ['parts','visual']}
        next_robot=read(root/'robot_development/bottle_v20_schedule.json',{}).get('state')
        planned_trial=read(root/'scissors_planned_program_review_execution/status.json',{}).get('state')
        if (root/'scissors_planned_program_evaluation/summary.json').exists():planned_trial='completed'
        raw_plan_report=read(root/'raw_plan_development3/status.json',{})
        raw_plan=reconciled_state(root/'raw_plan_execution',raw_plan_report.get('state') or read(root/'raw_plan_execution/status.json',{}).get('state'))
        recovery=read(root/'raw_plan_continuation.json',{})
        if recovery:
            recovery_report=read(Path(recovery['output'])/'status.json',{})
            raw_plan=reconciled_state(Path(recovery['job']),recovery_report.get('state'))
            raw_plan_report=recovery_report
            # All declared attempts may already have frozen evaluations even
            # when the final generation ended with a provider error. Keep that
            # failed generation row, but do not advertise an active wait forever.
            process=read(Path(recovery['job'])/'process_terminal.json',{})
            attempts=raw_plan_report.get('objects',[])
            if (process.get('process_wait_completed') and len(attempts)==raw_plan_report.get('total',-1)
                    and attempts and all(r.get('state') in terminal for r in attempts)):
                raw_plan='completed'
        done=all(n==10 for n in counts.values()) and capture_terminal==50 and robot_state in terminal and all(s in terminal for s in reviews.values()) and next_robot in terminal and planned_trial in terminal and raw_plan in terminal
        blocked=[str(p) for p in (root/'baseline_recovery10').glob('*_transport_block.json')
            if any(r['method']==p.name.removesuffix('_transport_block.json') and r.get('state')=='blocked_transport' for r in rows)]
        raw_block=(Path(recovery['output']) if recovery else root/'raw_plan_development3')/'transport_block.json'
        if raw_plan=='waiting_provider' and raw_block.exists():blocked.append(str(raw_block))
        review_counts={kind:sum(read(p,{}).get('state')=='completed' for p in (root/(kind+'_completed10')).glob('*/*/status.json')) for kind in ('parts','visual')}
        status=dict(state='completed' if done else 'waiting_provider' if blocked else 'running',
            updated_UTC=datetime.datetime.now(datetime.timezone.utc).isoformat(),baseline_terminal=counts,
            captures_terminal=capture_terminal,captures_successful=sum(x.get('state')=='completed' for x in captures),
            robot_state=robot_state,next_robot_state=next_robot,part_program_trial_review=planned_trial,review_jobs=reviews,provider_blocks=blocked,
            raw_plan_development=raw_plan,raw_plan_terminal=sum(r.get('state') in terminal for r in raw_plan_report.get('objects',[])),review_completed=review_counts,
            formal_model_trials=0,models_launched_by_this_monitor=0)
        (root/'completion_status.json').write_text(json.dumps(status,indent=2))
        signature=json.dumps({k:v for k,v in status.items() if k!='updated_UTC'},sort_keys=True)
        if signature!=previous and (time.monotonic()-last_refresh>300 or done):
            run('build_release_report.py','--root',root,'--output',report)
            with (root/'report_completion_build.log').open('a') as log:subprocess.run(
                ['/share/personal/xiangzishang/omnisugar/software/tectonic/tectonic','--only-cached',str(report)],env=env,stdout=log,stderr=log,check=True)
            last_refresh=time.monotonic();previous=signature
        if done:
            usage_roots=set(a.additional_usage_root)
            if recovery and Path(recovery['job']).parent!=root:usage_roots.add(Path(recovery['job']).parent)
            extra=[value for path in sorted(usage_roots) for value in ('--additional-root',path)]
            run('summarize_release_usage.py','--root',root,*extra)
            before=read(root/'manuscript_before.json')['sha256'];changed=[name for name,h in before.items() if hashlib.sha256(Path(name).read_bytes()).hexdigest()!=h]
            (root/'completion_manuscript_check.json').write_text(json.dumps(dict(files_checked=len(before),unchanged=not changed,changed_files=changed),indent=2))
            print(json.dumps(status),flush=True);return
        time.sleep(30)


if __name__=='__main__':main()
