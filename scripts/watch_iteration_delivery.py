"""Refresh local reports after already-dispatched jobs finish; no generation calls."""
from _bootstrap import ROOT
import argparse,datetime,json,os,subprocess,sys,time,hashlib
from pathlib import Path
from build_release_report import read


def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--root',type=Path,required=True);p.add_argument('--report-directory',type=Path,required=True);a=p.parse_args()
    root=a.root.resolve();release=root.parent/'uncalibrated_loop_v18';report=a.report_directory.resolve();last=0
    env=dict(os.environ,LD_LIBRARY_PATH='/share/personal/xiangzishang/omnisugar/envs/isaac/lib',
        FONTCONFIG_FILE=str(ROOT/'experiments/uncalibrated_loop_v15/report_fontconfig.conf'),
        XDG_CACHE_HOME='/share/personal/xiangzishang/omnisugar/software/tex-cache')
    terminal={'completed','failed','interrupted','stopped'}
    def call(command):
        with (root/'delivery_refresh.log').open('a') as f:subprocess.run(list(map(str,command)),env=env,stdout=f,stderr=f,check=True)
    while True:
        native=read(root/'native_runtime_active.json',{})
        jobs={name:root/name for name in ['raw_v21_review_execution','component_feedback_mug_review_execution',
            'component_feedback_clamp_review_execution','robot_v21_execution']}
        if native:jobs['native_backend']=Path(native['execution'])
        for shard in (0,1):
            name=f'orientation_review{shard}_execution'
            if (root/name).exists():jobs[name]=root/name
        for name in ('raw_v22_clamp_execution','raw_v22_clamp_review_execution',
                     'raw_v23_parts2_execution','raw_v23_parts2_review_execution'):
            if (root/name).exists():jobs[name]=root/name
        states={name:read(path/'status.json',{}).get('state') for name,path in jobs.items()}
        if native and states.get('native_backend') in terminal:
            native_status=read(Path(native['status']),{})
            evaluation=root/'bundlesdf_dense_evaluation'
            if native_status.get('objects') and not evaluation.exists():
                try:
                    call([sys.executable,ROOT/'scripts/evaluate_dense_bundlesdf_cohort.py',
                        '--generation-root',Path(native['status']).parent,
                        '--source-root',root.parent/'uncalibrated_loop_v19/dense_rgbd3','--output',evaluation])
                except subprocess.CalledProcessError as exc:
                    (root/'dense_evaluation_failure.json').write_text(json.dumps(dict(error=str(exc))))
        done=all(state in terminal for state in states.values())
        status=dict(updated_UTC=datetime.datetime.now(datetime.timezone.utc).isoformat(),
            state='attempts_finished' if done else 'running',jobs=states,formal_model_trials=0,research_complete=False,
            generation_calls_launched_by_monitor=0)
        (root/'delivery_monitor_status.json').write_text(json.dumps(status,indent=2))
        if done or time.monotonic()-last>120:
            for script,source,filename in [('build_release_report.py',release,'progress_1120.tex'),('build_iteration_report.py',root,'iteration_1120.tex')]:
                call([sys.executable,ROOT/'scripts'/script,'--root',source,'--output',report/filename])
                call(['/share/personal/xiangzishang/omnisugar/software/tectonic/tectonic','--only-cached',report/filename])
            last=time.monotonic()
        if done:
            call([sys.executable,ROOT/'scripts/summarize_release_usage.py','--root',release,
                '--additional-root',root.parent/'uncalibrated_loop_v19','--additional-root',root])
            before=read(release/'manuscript_before.json')['sha256']
            changed=[name for name,h in before.items() if hashlib.sha256((ROOT/name).read_bytes()).hexdigest()!=h]
            (root/'manuscript_check.json').write_text(json.dumps(dict(files_checked=len(before),unchanged=not changed,changed_files=changed),indent=2))
            print(json.dumps(status));return
        time.sleep(30)


if __name__=='__main__':main()
