"""Restore recorded Python dependencies and execute the native dense-input cohort."""
from _bootstrap import ROOT
import argparse
import hashlib
import importlib.metadata
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import time

from project_paths import WORKSPACE
from runtime.recorded_process import run_recorded


def same_stage_command(previous, current):
    """A reused stage can retain an older report path across several resumes."""
    old=list(map(str,previous));new=list(map(str,current))
    if '--report' in old and '--report' in new:
        i=old.index('--report')+1;j=new.index('--report')+1
        if Path(old[i]).name!=Path(new[j]).name:return False
        old[i]=new[j]
    return old==new


def native_sensor_sources(case):
    """The filter changes only masks; sensor files remain in the original export."""
    native=Path(case)/'segmentation/native';filtered=Path(case)/'segmentation/plane_filtered'
    sources={name:(filtered if name=='masks' else native)/name for name in ('rgb','depth','masks','cam_K.txt')}
    expected={f'{i:06d}.png' for i in range(72)}
    if not sources['cam_K.txt'].is_file():raise ValueError('Missing factory camera intrinsics')
    for name in ('rgb','depth','masks'):
        if {p.name for p in sources[name].glob('*.png')}!=expected:
            raise ValueError('Expected the frozen 72-frame cohort in '+str(sources[name]))
    return sources


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--runtime', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--inputs', type=Path, required=True)
    parser.add_argument('--gpu', default='3')
    parser.add_argument('--resume-from', type=Path, help='Preserve a failed record and reuse verified completed dependency stages')
    args = parser.parse_args()
    runtime = args.runtime.resolve()
    output = args.output.resolve()
    output.mkdir(parents=True, exist_ok=False)
    project = WORKSPACE / 'code/active_reconstruction_agent'
    historical = project / 'experiments/uncalibrated_loop_v9'
    manifest = json.loads((historical / 'bundlesdf_python_environment.json').read_text())
    from runtime.native_source import prepare_bundlesdf_source
    source = prepare_bundlesdf_source(runtime/'source/BundleSDF',output/'native_source')
    target = runtime / 'python_modules'
    deps = runtime / 'dependencies'
    build = runtime / 'build/BundleTrack_py311_shared'
    pytorch3d = runtime / 'source/pytorch3d'
    open3d = WORKSPACE / 'omnisugar/software/open3d-baseline-py311'
    modules = [ROOT/'src',target, build, source, source / 'mycuda', pytorch3d, open3d, runtime / 'download_dependencies']
    env = dict(os.environ, PYTHONPATH=':'.join(map(str, modules)),
               PATH=str(deps / 'nvvm/bin') + ':' + str(deps / 'bin') + ':' + os.environ['PATH'],
               LD_LIBRARY_PATH=str(runtime / 'opencv/lib') + ':' + str(deps / 'lib'),
               CUDA_HOME=str(deps), CUDA_VISIBLE_DEVICES=args.gpu,
               CC=str(deps / 'bin/x86_64-conda-linux-gnu-cc'),
               CXX=str(deps / 'bin/x86_64-conda-linux-gnu-c++'),
               CUDAHOSTCXX=str(deps / 'bin/x86_64-conda-linux-gnu-c++'),
               CPATH=str(deps / 'targets/x86_64-linux/include') + ':' + str(deps / 'include/eigen3'),
               TORCH_CUDA_ARCH_LIST='12.0', MAX_JOBS='4', OMP_NUM_THREADS='4',
               OPENBLAS_NUM_THREADS='4', PYOPENGL_PLATFORM='egl', EGL_DEVICE_ID=args.gpu, MPLBACKEND='Agg')
    stages, cases = [], []
    previous={}
    if args.resume_from:
        prior=json.loads((args.resume_from/'status.json').read_text())
        if prior['state']!='failed' or Path(prior['runtime'])!=runtime or prior.get('objects'):
            raise ValueError('Dependency continuation requires a failed setup in this runtime, with no native object run')
        previous={r['stage']:r for r in prior['stages'] if r['state']=='completed'}
        installed={d.metadata['Name'].lower().replace('_','-'):d.version for d in importlib.metadata.distributions(path=[str(target)])}
        if 'python_packages' in previous:
            packages=manifest['packages']+[dict(name=k,version=v) for k,v in
                [('pyrender','0.1.45'),('PyOpenGL','3.1.0'),('freetype-py','2.5.1'),('xatlas','0.0.11')]]
            for package in packages:
                if installed.get(package['name'].lower().replace('_','-'))!=package['version']:
                    raise ValueError('Installed dependency differs: '+package['name'])
        if 'pytorch3d_checkout' in previous:
            if subprocess.check_output(['git','rev-parse','HEAD'],cwd=pytorch3d,text=True).strip()!=manifest['pytorch3d_commit']:
                raise ValueError('PyTorch3D checkout differs from recorded commit')
        (output/'continuation.json').write_text(json.dumps(dict(previous=str(args.resume_from.resolve()),
            verified_package_versions=installed,original_failure_preserved=True,
            cuda_build_rechecked=True),indent=2))
    state = dict(state='running', runtime=str(runtime), stages=stages, objects=cases,
                 model_requests=0, camera_extrinsics_supplied=False, GT_supplied=False,
                 input_scope='72-frame dense sequence per object, separate from the 12-photo table',
                 original_environment_modified=False)

    def save():
        temporary = output / 'status.tmp'
        temporary.write_text(json.dumps(state, indent=2))
        temporary.replace(output / 'status.json')

    def run(name, command, cwd=None):
        if name in previous and name!='cuda_extensions':
            old=previous[name]
            if not same_stage_command(old['command'],command):raise ValueError('Completed stage command changed: '+name)
            stages.append(dict(old,reused_from=str(args.resume_from.resolve())))
            (output/(name+'.log')).write_text('Reused verified completed stage; original log: '+str(args.resume_from/(name+'.log'))+'\n')
            save();return
        row = dict(stage=name, state='running', command=list(map(str, command)))
        stages.append(row)
        save()
        start = time.monotonic()
        with (output / (name + '.log')).open('w') as log:
            result = subprocess.run(row['command'], cwd=cwd, env=env, stdout=log, stderr=log)
        row.update(state='completed' if result.returncode == 0 else 'failed',
                   exit_code=result.returncode, elapsed_s=time.monotonic() - start)
        save()
        if result.returncode:
            raise RuntimeError(name + ' failed; retained log has the cause')

    try:
        source_inputs={identity:native_sensor_sources(args.inputs.resolve()/identity)
            for identity in ('ycb_035_power_drill','ycb_025_mug','fusion_53728_43e862fe')}
        (output/'input_preflight.json').write_text(json.dumps({identity:{k:str(p) for k,p in paths.items()}
            for identity,paths in source_inputs.items()},indent=2))
        packages = [r['name'] + '==' + r['version'] for r in manifest['packages']]
        packages += ['pyrender==0.1.45', 'PyOpenGL==3.1.0', 'freetype-py==2.5.1', 'xatlas==0.0.11']
        run('python_packages', [sys.executable, '-m', 'pip', 'install', '--index-url', 'https://pypi.org/simple', '--no-deps', '--target', target,
            '--report', output / 'python_install_report.json', '--find-links',
            'https://nvidia-kaolin.s3.us-east-2.amazonaws.com/torch-2.7.0_cu128.html', *packages])
        # Only the upstream pure-PyTorch transforms are used, as in the recorded runtime.
        run('pytorch3d_clone', ['git', 'clone', '--filter=blob:none', '--no-checkout',
            'https://github.com/facebookresearch/pytorch3d.git', pytorch3d])
        run('pytorch3d_checkout', ['git', 'checkout', '--detach', manifest['pytorch3d_commit']], pytorch3d)
        # Compile inside the private copy; neither the upstream clone nor shared Python is changed.
        run('cuda_extensions', [sys.executable, 'setup.py', 'build_ext', '--inplace'], source / 'mycuda')
        for alias,library in [('EGL','libEGL.so.1'),('GL','libGL.so.1')]:
            link=deps/'lib'/alias
            if not link.exists():link.symlink_to(library)
        weight_record = json.loads((project / 'experiments/uncalibrated_loop_v11/loftr_weight_source.json').read_text())
        weight = source / 'BundleTrack/LoFTR/weights/outdoor_ds.ckpt'
        weight.parent.mkdir(exist_ok=True, parents=True)
        if not weight.exists():
            # Restore the downloader version actually used in v11; plain urllib
            # receives Drive's virus-scan confirmation HTML rather than weights.
            run('weight_downloader', [sys.executable, '-m', 'pip', 'install', '--index-url',
                'https://pypi.org/simple', '--no-deps', '--target', target, 'gdown==6.5.1'])
            run('weight_downloader_dependencies', [sys.executable, '-m', 'pip', 'install', '--index-url',
                'https://pypi.org/simple', '--target', runtime/'download_dependencies',
                '--report', output/'download_dependency_report.json', 'beautifulsoup4'])
            partial = weight.with_suffix('.gdown_download')
            run('weight_download', [sys.executable, '-m', 'gdown',
                'https://drive.google.com/uc?id=' + weight_record['file_id'], '-O', partial])
            if hashlib.sha256(partial.read_bytes()).hexdigest() != weight_record['sha256']:
                raise ValueError('Downloaded LoFTR weight does not match the recorded SHA256')
            partial.replace(weight)
        if hashlib.sha256(weight.read_bytes()).hexdigest() != weight_record['sha256']:
            raise ValueError('LoFTR weight hash differs')
        (output / 'weight_verified.json').write_text(json.dumps(dict(
            sha256=weight_record['sha256'], path=str(weight), source_record=str(weight_record['folder'])), indent=2))
        run('full_import', [sys.executable, '-c',
            'import my_cpp; import torch, kaolin; from mycuda import common; import gridencoder; '
            'from pytorch3d.transforms import so3_log_map; import run_custom; '
            'from loftr_wrapper import LoftrRunner; LoftrRunner(); print("full native imports and weights passed")'], source)
        run('renderer_check', [sys.executable, '-c',
            'import my_cpp; import numpy as np, trimesh, pyrender; '
            's=pyrender.Scene(); s.add(pyrender.Mesh.from_trimesh(trimesh.creation.box(extents=[.1,.1,.1]))); '
            'pose=np.eye(4); pose[2,3]=.5; s.add(pyrender.PerspectiveCamera(yfov=1.0),pose=pose); '
            'r=pyrender.OffscreenRenderer(64,64); color,depth=r.render(s); '
            'assert np.isfinite(depth).all() and (depth>0).any(); '
            'print("EGL render passed",float(depth[depth>0].min())); r.delete()'], source)
        state['full_runtime_import_verified'] = True
        save()
        for identity in ('ycb_035_power_drill', 'ycb_025_mug', 'fusion_53728_43e862fe'):
            originals=source_inputs[identity]
            job = output / identity
            job.mkdir()
            native = job / 'input'
            native.mkdir()
            shutil.copy2(originals['cam_K.txt'], native / 'cam_K.txt')
            for name in ('rgb', 'depth', 'masks'):
                (native / name).mkdir()
                for path in originals[name].glob('*.png'):
                    shutil.copy2(path, native / name / path.name)
            inputs = sorted(p for p in native.rglob('*') if p.is_file())
            (job / 'input_manifest.json').write_text(json.dumps(dict(
                source=str(native), sha256={str(p.relative_to(native)): hashlib.sha256(p.read_bytes()).hexdigest()
                                           for p in inputs}, GT_supplied=False, camera_extrinsics_supplied=False), indent=2))
            command = [sys.executable, str(source / 'run_custom.py'), '--mode', 'run_video',
                       '--video_dir', str(native), '--out_folder', str(job / 'output'),
                       '--use_segmenter', '0', '--use_gui', '0', '--stride', '1', '--debug_level', '1']
            row = dict(object=identity, state='running', job=str(job))
            cases.append(row)
            (job / 'status.json').write_text(json.dumps(dict(state='running', command=command)))
            save()
            start = time.monotonic()
            with (job / 'run.log').open('w') as log:
                result, interruption = run_recorded(command, job, log, env, source)
            row.update(state='completed' if result.returncode == 0 else 'failed',
                       exit_code=result.returncode, interruption_signal=interruption,
                       elapsed_s=time.monotonic() - start,
                       final_mesh_exists=(job / 'output/textured_mesh.obj').is_file())
            (job / 'status.json').write_text(json.dumps(row, indent=2))
            save()
            if interruption:
                raise RuntimeError('Native cohort interrupted')
        state['state'] = 'attempts_finished'
        state['full_bundlesdf_reconstruction_verified'] = all(
            r['state'] == 'completed' and r['final_mesh_exists'] for r in cases)
    except Exception as exc:
        state.update(state='failed', error=type(exc).__name__ + ': ' + str(exc))
        save()
        raise
    save()


if __name__ == '__main__':
    main()
