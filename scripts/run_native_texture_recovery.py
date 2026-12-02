"""Recorded native texture recovery and offline evaluation, preserving failed run."""
from _bootstrap import ROOT
from project_paths import WORKSPACE
import argparse,json,os,shutil,subprocess,sys,time
from pathlib import Path
from runtime.recorded_process import run_recorded


def main():
    p=argparse.ArgumentParser();p.add_argument('--source',type=Path,required=True);p.add_argument('--output',type=Path,required=True)
    p.add_argument('--patched-source',type=Path,required=True);p.add_argument('--evaluation-case',type=Path,required=True);a=p.parse_args()
    job=a.output.resolve();job.mkdir(parents=True,exist_ok=False);runtime=WORKSPACE/'omnisugar/software/bundlesdf_1120'
    native=runtime/'source/BundleSDF';deps=runtime/'dependencies'
    modules=[ROOT/'src',ROOT/'scripts',runtime/'python_modules',runtime/'build/BundleTrack_py311_shared',a.patched_source,native/'mycuda',runtime/'source/pytorch3d',WORKSPACE/'omnisugar/software/open3d-baseline-py311',runtime/'download_dependencies']
    env=dict(os.environ,PYTHONPATH=':'.join(map(str,modules)),LD_LIBRARY_PATH=str(runtime/'opencv/lib')+':'+str(deps/'lib'),
        CUDA_VISIBLE_DEVICES='3',PYOPENGL_PLATFORM='egl',EGL_DEVICE_ID='3',OMP_NUM_THREADS='4',OPENBLAS_NUM_THREADS='4',MPLBACKEND='Agg')
    state=dict(state='running',source=str(a.source.resolve()),retraining=False,original_failure_preserved=True)
    def save():(job/'status.json').write_text(json.dumps(state,indent=2))
    save();start=time.monotonic()
    command=[sys.executable,str(ROOT/'scripts/recover_native_texture.py'),'--source',str(a.source.resolve()),'--output',str(job/'output'),'--patched-source',str(a.patched_source.resolve())]
    with (job/'run.log').open('w') as log:result,interruption=run_recorded(command,job,log,env,ROOT)
    state.update(state='completed' if result.returncode==0 else 'failed',exit_code=result.returncode,elapsed_s=time.monotonic()-start,interruption_signal=interruption)
    if result.returncode==0:
        (job/'output/ob_in_cam').mkdir();shutil.copy2(a.source/'output/ob_in_cam/000000.txt',job/'output/ob_in_cam/000000.txt')
    save()
    if result.returncode:raise SystemExit(result.returncode)
    with (job/'evaluation.log').open('w') as log:
        subprocess.run([sys.executable,str(ROOT/'scripts/evaluate_native_bundlesdf.py'),'--job',str(job),
            '--case',str(a.evaluation_case.resolve()),'--output',str(job/'evaluation'),'--input-regime','dense'],
            env=dict(os.environ,PYTHONPATH=str(ROOT/'src')+':'+str(ROOT/'scripts')),stdout=log,stderr=log,check=True)
    print(json.dumps(state))


if __name__=='__main__':main()
