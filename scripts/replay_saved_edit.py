"""Replay one recorded edit on its recorded seed with frozen current tools.

This diagnoses execution changes without new model calls. It is not a new
autonomous success, physical trial, or independent quality acceptance.
"""
from _bootstrap import ROOT
import argparse,hashlib,json,os,shutil,subprocess
from pathlib import Path
from project_paths import WORKSPACE


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--source',type=Path,required=True)
    p.add_argument('--checkpoint',type=int,required=True)
    p.add_argument('--execution',type=int,required=True)
    p.add_argument('--code',type=Path,help='Explicit developer diagnostic program instead of the saved edit; both hashes are recorded, never called a verbatim replay')
    p.add_argument('--stage',choices=['appearance','geometry'],required=True)
    p.add_argument('--output',type=Path,required=True)
    a=p.parse_args();source=a.source.resolve();out=a.output.resolve()
    if not any((source/n).is_file() for n in ('metadata.json','failure.json')):
        raise ValueError('Only replay an ended source')
    seed=source/'renders'/str(a.checkpoint);original_code=source/'scripts'/f'{a.execution}.py'
    out.mkdir(parents=True,exist_ok=False);shutil.copytree(source/'inputs',out/'inputs')
    shutil.copy2(seed/'scene.blend',out/'inputs/prior_scene.blend')
    code=out/'accepted.py';shutil.copy2(a.code.resolve() if a.code else original_code,code)
    cal=json.loads((out/'inputs/cameras.json').read_text())
    cal.update(retained_scene=dict(filename='prior_scene.blend',sha256=hashlib.sha256((seed/'scene.blend').read_bytes()).hexdigest()),
        edit_contract=dict(stage=a.stage,require_geometry_change=a.stage=='geometry'),solid_tools=True)
    (out/'inputs/cameras.json').write_text(json.dumps(cal,indent=2))
    from preflight_runner import snapshot_source,retire_execution_copy
    frozen,_=snapshot_source(out,[])
    from policy.viga_adapter import BLENDER
    from policy.verification_evidence import geometry_signature,mesh_edit_guard
    command=[str(BLENDER),'--background','--factory-startup','--threads','4','--python-exit-code','2',
        '--python',str(frozen/'scripts/blender_viga_render.py'),'--',str(code),str(out/'renders/1'),
        str(out/'scene.blend'),str(out/'inputs/cameras.json')]
    (out/'plan.json').write_text(json.dumps(dict(source=str(source),checkpoint=a.checkpoint,execution=a.execution,
        original_code_sha256=hashlib.sha256(original_code.read_bytes()).hexdigest(),
        executed_code_sha256=hashlib.sha256(code.read_bytes()).hexdigest(),verbatim_saved_edit=a.code is None,
        developer_alternate_code=str(a.code.resolve()) if a.code else None,
        stage=a.stage,API_calls=0,GT_read=False,scope=__doc__),indent=2))
    (out/'status.json').write_text('{"state":"running"}')
    env={**os.environ,'RECONSTRUCTION_WORKSPACE':str(WORKSPACE),
        'LD_LIBRARY_PATH':str(WORKSPACE/'omnisugar/envs/isaac/lib'),
        'OPENBLAS_NUM_THREADS':'4','OMP_NUM_THREADS':'4'}
    with (out/'blender.log').open('w') as log:
        result=subprocess.run(command,env=env,stdout=log,stderr=subprocess.STDOUT)
    report=dict(exit_code=result.returncode,API_calls=0,GT_read=False,full_asset_accepted=False,autonomous_success=False)
    if result.returncode==0:
        report.update(geometry_unchanged=geometry_signature(out/'mesh.ply')==geometry_signature(seed/'mesh.ply'),
            mesh_guard=mesh_edit_guard(out/'mesh.ply',seed/'mesh.ply'))
        if a.stage=='appearance' and not report['geometry_unchanged']:
            raise ValueError('Appearance-only replay changed geometry')
        (out/'metadata.json').write_text(json.dumps(dict(accepted_execution=1,developer_replay=True,
            full_asset_accepted=False,source_asset=str(source)),indent=2))
    (out/'report.json').write_text(json.dumps(report,indent=2))
    (out/'status.json').write_text(json.dumps(dict(state='completed' if result.returncode==0 else 'failed')))
    retire_execution_copy(out);print(json.dumps(report,indent=2))
    return result.returncode


if __name__=='__main__':raise SystemExit(main())
