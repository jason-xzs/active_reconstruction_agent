"""Repeat a recorded development robot setup with current code and account login."""
from _bootstrap import ROOT
import argparse,json,os,subprocess,sys,time
from pathlib import Path
from preflight_runner import run_simulation
from run_development_cohort import save


def main():
    p=argparse.ArgumentParser();p.add_argument('--reference',type=Path,required=True);p.add_argument('--output',type=Path,required=True);a=p.parse_args()
    out=a.output.resolve();out.mkdir(parents=True,exist_ok=False)
    original=json.loads((a.reference/'source_manifest.json').read_text())['command'];command=list(original)
    command[1]=str(ROOT/'src/simulation.py');command[command.index('--output-dir')+1]=str(out)
    save(out/'regression_protocol.json',dict(reference=str(a.reference.resolve()),command=command,
        changed='Current source/workflows; same object, initial offset/yaw, images, limits and rendering device.',
        formal_test=False,known_camera_extrinsics_online=False,GT_online=False,grasp_success_rate_metric=False))
    save(out/'status.json',dict(state='running'));started=time.monotonic()
    # Match the installed Isaac runtime used by the normal launch entry; its
    # USD/MaterialX plugins depend on libraries absent from the shell defaults.
    library='/share/personal/xiangzishang/omnisugar/envs/isaac/lib'
    os.environ['LD_LIBRARY_PATH']=library+(':'+os.environ['LD_LIBRARY_PATH'] if os.environ.get('LD_LIBRARY_PATH') else '')
    try:
        code=run_simulation(out,command)
        save(out/'status.json',dict(state='completed' if code==0 else 'failed',exit_code=code,elapsed_s=time.monotonic()-started))
    except Exception as error:
        save(out/'status.json',dict(state='failed',error=type(error).__name__+': '+str(error)));raise
    summary=out/'harness/summary.json'
    asset=json.loads(summary.read_text()).get('latest_asset') if summary.exists() else None
    if asset:
        env=dict(os.environ,LD_LIBRARY_PATH='/share/personal/xiangzishang/omnisugar/envs/isaac/lib')
        for script,args in [('audit_unknown_episode.py',['--episode',str(out)]),
                           ('evaluate_unknown_robot.py',['--episode',str(out),'--asset',asset,'--output',str(out/'evaluation/final_shape.json')]),
                            ('evaluate_robot_asset_history.py',['--episode',str(out)])]:
            with (out/(script+'.log')).open('w') as log:result=subprocess.run([sys.executable,str(ROOT/'scripts'/script),*args],stdout=log,stderr=log,env=env)
            if result.returncode:save(out/(script+'_failure.json'),dict(exit_code=result.returncode,evaluator_failure=True))
    return code


if __name__=='__main__':raise SystemExit(main())
