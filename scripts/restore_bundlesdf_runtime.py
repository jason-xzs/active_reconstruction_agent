"""Restore the recorded native backend into persistent, isolated directories."""
from _bootstrap import ROOT
import argparse,hashlib,json,os,shutil,subprocess,sys,sysconfig,time
from pathlib import Path
from project_paths import WORKSPACE


def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--output',type=Path,required=True);p.add_argument('--runtime',type=Path,required=True)
    p.add_argument('--offline-lock',type=Path,help='Explicit local package URLs, separately SHA256-verified against the original manifest')
    p.add_argument('--resume-from',type=Path,help='Failed build record in the same persistent runtime; verify completed stages before reuse');a=p.parse_args()
    out=a.output.resolve();out.mkdir(parents=True,exist_ok=False);runtime=a.runtime.resolve()
    previous={}
    if a.resume_from:
        prior=json.loads((a.resume_from/'status.json').read_text())
        if prior['state']!='failed' or Path(prior['runtime']).resolve()!=runtime:raise ValueError('Resume requires a failed record for this exact runtime')
        previous={r['stage']:r for r in prior['stages'] if r['state']=='completed'}
    elif runtime.exists() and any(runtime.iterdir()):raise ValueError('Preserve a nonempty runtime; recovery must verify each completed stage')
    runtime.mkdir(parents=True,exist_ok=True)
    old=WORKSPACE/'code/active_reconstruction_agent/experiments/uncalibrated_loop_v11';snapshot=json.loads((old/'bundlesdf_native_environment.json').read_text())
    manifest=json.loads((old/'bundlesdf_build_manifest.json').read_text());deps=runtime/'dependencies';records=[]
    if previous:
        installed={r['name']:r for f in (deps/'conda-meta').glob('*.json') for r in [json.loads(f.read_text())]}
        for r in snapshot['conda_packages']:
            if r['name'] not in installed or any(installed[r['name']][k]!=r[k] for k in ('version','build')):
                raise ValueError('Installed package differs from frozen environment: '+r['name'])
        for name,ref in [('opencv',manifest['opencv_commit']),('opencv_contrib','4.12.0')]:
            if name+'_checkout' in previous:
                source=runtime/'source'/name
                head=subprocess.check_output(['git','rev-parse','HEAD'],cwd=source,text=True).strip()
                # A shallow fetch of an explicit tag records FETCH_HEAD without
                # necessarily creating refs/tags/<tag> locally.
                fetched=(source/'.git/FETCH_HEAD').read_text()
                if name=='opencv_contrib' and "tag '"+ref+"'" not in fetched:
                    raise ValueError('Recorded shallow fetch does not name the pinned tag')
                wanted=subprocess.check_output(['git','rev-parse',('FETCH_HEAD' if name=='opencv_contrib' else ref)+'^{commit}'],cwd=source,text=True).strip()
                if head!=wanted or subprocess.check_output(['git','status','--porcelain'],cwd=source,text=True).strip():
                    raise ValueError('Completed checkout was modified: '+name)
        (out/'continuation.json').write_text(json.dumps(dict(source=str(a.resume_from.resolve()),
            verified_installed_packages=len(snapshot['conda_packages']),prior_failure_preserved=True),indent=2))
    env=dict(os.environ,OMP_NUM_THREADS='4',OPENBLAS_NUM_THREADS='4',MAX_JOBS='4')
    def run(name,command,cwd=None,environment=None):
        if name in previous and name!='cuda_compile_smoke':
            retained=previous[name]
            if retained['command']!=list(map(str,command)):raise ValueError('Completed stage command changed: '+name)
            records.append(dict(retained,reused_from=str(a.resume_from.resolve())));return
        row=dict(stage=name,state='running',command=list(map(str,command)));records.append(row)
        (out/'status.json').write_text(json.dumps(dict(state='running',stages=records,runtime=str(runtime)),indent=2));start=time.monotonic()
        with (out/(name+'.log')).open('w') as f:r=subprocess.run(list(map(str,command)),cwd=cwd,env=environment or env,stdout=f,stderr=f)
        row.update(state='completed' if r.returncode==0 else 'failed',exit_code=r.returncode,elapsed_s=time.monotonic()-start)
        if r.returncode:raise RuntimeError(name+' failed; see retained log')
    def checkout(name,repo,ref):
        dst=runtime/'source'/name;dst.mkdir(parents=True,exist_ok=a.resume_from is not None)
        run(name+'_init',['git','init',dst]);run(name+'_remote',['git','remote','add','origin',repo],dst)
        run(name+'_fetch',['git','fetch','--depth','1','origin',ref],dst);run(name+'_checkout',['git','checkout','--detach','FETCH_HEAD'],dst)
        return dst
    try:
        specs=[f"{r['name']}={r['version']}={r['build']}" for r in snapshot['conda_packages']]
        (out/'package_specs.txt').write_text('\n'.join(specs)+'\n')
        channels=sorted(set(r['channel'].removesuffix('/'+r['subdir']) for r in snapshot['conda_packages']))
        command=['/root/miniforge/bin/mamba','create','--yes','--prefix',deps,'--override-channels']
        for channel in channels:command+=['--channel',channel]
        command+=['--file',out/'package_specs.txt']
        if a.offline_lock:command=['/root/miniforge/bin/conda','create','--yes','--offline','--prefix',deps,'--file',a.offline_lock]
        run('restore_packages',command)
        opencv=checkout('opencv','https://github.com/opencv/opencv.git',manifest['opencv_commit'])
        contrib=checkout('opencv_contrib','https://github.com/opencv/opencv_contrib.git','4.12.0')
        build=runtime/'build/opencv';install=runtime/'opencv'
        mapping={'/tmp/ara-bundlesdf-pinned-v9':str(deps),'/tmp/ara-opencv-v11':str(opencv),
            '/tmp/ara-opencv-contrib-v11':str(contrib),'/tmp/ara-opencv-build-v11':str(build),'/tmp/ara-opencv-cuda-v11':str(install)}
        command=json.loads((old/'opencv_v2_configuration_command.json').read_text())
        for i,value in enumerate(command):
            for before,after in mapping.items():value=value.replace(before,after)
            command[i]=value
        native=dict(env,PATH=str(deps/'nvvm/bin')+':'+str(deps/'bin')+':'+env['PATH'],LD_LIBRARY_PATH=str(deps/'lib'),CUDAHOSTCXX=str(deps/'bin/x86_64-conda-linux-gnu-c++'))
        smoke=out/'cuda_toolchain_smoke.cu';smoke.write_text('extern "C" __global__ void smoke(float *x) { x[threadIdx.x] = 1.f; }\n')
        run('cuda_compile_smoke',[deps/'bin/nvcc','-ccbin',deps/'bin/x86_64-conda-linux-gnu-c++',
            '-arch=sm_120','-c',smoke,'-o',out/'cuda_toolchain_smoke.o'],environment=native)
        run('opencv_configure',command,environment=native);run('opencv_build',[deps/'bin/cmake','--build',build,'--parallel','6'],environment=native)
        run('opencv_install',[deps/'bin/cmake','--install',build],environment=native)
        upstream=WORKSPACE/'code/upstream/BundleSDF';revision=subprocess.check_output(['git','rev-parse','HEAD'],cwd=upstream,text=True).strip()
        if revision!=manifest['upstream_commit']:raise ValueError('Recorded BundleSDF revision differs')
        source=runtime/'source/BundleSDF'
        if 'recorded_compatibility' in previous:
            for row in manifest['modified_files']:
                if hashlib.sha256((source/row['path']).read_bytes()).hexdigest()!=row['compatible_sha256']:
                    raise ValueError('Retained compatibility source changed: '+row['path'])
        else:shutil.copytree(upstream,source,ignore=shutil.ignore_patterns('.git','__pycache__'))
        run('recorded_compatibility',['patch','-p1','--input',old/'bundlesdf_compatibility.patch'],source)
        native['LD_LIBRARY_PATH']=str(install/'lib')+':'+str(deps/'lib')
        library_dir=Path(sysconfig.get_config_var('LIBDIR'))
        libraries=[library_dir/sysconfig.get_config_var('LDLIBRARY'),
            library_dir/f'libpython{sys.version_info.major}.{sys.version_info.minor}.so']
        python_library=next((p for p in libraries if p.is_file()),None)
        if python_library is None:raise ValueError('Current Python development library is unavailable')
        build=runtime/'build/BundleTrack_py311_shared'
        command=[deps/'bin/cmake','-S',source/'BundleTrack','-B',build,'-G','Ninja',
            '-DCMAKE_C_COMPILER='+str(deps/'bin/x86_64-conda-linux-gnu-cc'),
            '-DCMAKE_CXX_COMPILER='+str(deps/'bin/x86_64-conda-linux-gnu-c++'),
            '-DCMAKE_CUDA_COMPILER='+str(deps/'bin/nvcc'),
            '-DCUDA_TOOLKIT_ROOT_DIR='+str(deps/'targets/x86_64-linux'),
            '-DCUDA_NVCC_EXECUTABLE='+str(deps/'bin/nvcc'),
            '-DCMAKE_CUDA_FLAGS=-ccbin='+str(deps/'bin/x86_64-conda-linux-gnu-c++'),
            '-DOpenCV_DIR='+str(install/'lib/cmake/opencv4'),'-DCMAKE_PREFIX_PATH='+str(install)+';'+str(deps),
            '-DPython_EXECUTABLE='+sys.executable,'-DPYTHON_EXECUTABLE='+sys.executable,
            '-DPYBIND11_FINDPYTHON=ON',
            '-DPYTHON_INCLUDE_DIRS='+sysconfig.get_path('include'),
            '-DPython_INCLUDE_DIR='+sysconfig.get_path('include'),
            '-DPython_LIBRARY='+str(python_library)]
        run('bundle_configure',command,environment=native);run('bundle_build',[deps/'bin/cmake','--build',build,'--parallel','4'],environment=native)
        run('native_import',[sys.executable,'-c','import my_cpp; print("native BundleTrack import passed")'],environment=dict(native,PYTHONPATH=str(build)))
        final='native_tracking_library_ready'
    except Exception as exc:
        final='failed';(out/'failure.json').write_text(json.dumps(dict(error=type(exc).__name__+': '+str(exc),completed_stages_reusable=True,original_environment_modified=False),indent=2))
    (out/'status.json').write_text(json.dumps(dict(state=final,stages=records,runtime=str(runtime),temporary_paths_used=False,
        original_environment_modified=False,full_bundlesdf_reconstruction_verified=False,
        remaining='Python CUDA extensions and full native run must pass after the tracking library is restored.'),indent=2))
    if final=='failed':raise SystemExit(1)


if __name__=='__main__':main()
