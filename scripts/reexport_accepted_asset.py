"""Re-export an ended native checkpoint without model calls or new editing.

Original artifacts remain unchanged. This checks export fidelity, not appearance
acceptance, a new Agent success, or the original physical episode outcome.
"""
from _bootstrap import ROOT
import argparse
import hashlib
import json
import os
from pathlib import Path
from project_paths import WORKSPACE
import shutil
import subprocess


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--asset',type=Path,required=True);p.add_argument('--output',type=Path,required=True)
    a=p.parse_args();source=a.asset.resolve();out=a.output.resolve()
    if not (source/'metadata.json').is_file():raise ValueError('Use an ended checkpoint with metadata')
    out.mkdir(parents=True,exist_ok=False);inputs=out/'inputs';inputs.mkdir()
    for f in (source/'inputs').iterdir():
        if f.suffix in ('.png','.json'):shutil.copy2(f,inputs/f.name)
    scene=inputs/'prior_scene.blend';shutil.copy2(source/'scene.blend',scene)
    cal=json.loads((inputs/'cameras.json').read_text())
    cal.update(retained_scene=dict(filename=scene.name,sha256=hashlib.sha256(scene.read_bytes()).hexdigest()),
        appearance_mode='authored',constant_color_fastpath=True,edit_contract=dict(stage='inspection'),
        previous_code_is_context=True)
    for key in ('appearance_transfer','edit_geometry_reference','baseline_geometry_signature'):
        cal.pop(key,None)
    (inputs/'cameras.json').write_text(json.dumps(cal,indent=2))
    (out/'accepted.py').write_text('import bpy\n# Retain the accepted native scene exactly. Export-only replay.\n')
    from preflight_runner import snapshot_source,retire_execution_copy
    frozen,_=snapshot_source(out,[])
    from policy.viga_adapter import BLENDER
    (out/'status.json').write_text('{"state":"running"}')
    env={**os.environ,'RECONSTRUCTION_WORKSPACE':str(WORKSPACE),
         'LD_LIBRARY_PATH':str(WORKSPACE/'omnisugar/envs/isaac/lib')}
    command=[str(BLENDER),'--background','--factory-startup','--threads','4','--python-exit-code','2',
        '--python',str(frozen/'scripts/blender_viga_render.py'),'--',str(out/'accepted.py'),str(out/'renders/1'),
        str(out/'scene.blend'),str(inputs/'cameras.json')]
    with (out/'blender.log').open('w') as log:
        code=subprocess.run(command,env=env,stdout=log,stderr=subprocess.STDOUT).returncode
    report=dict(source=str(source),source_scene_sha256=hashlib.sha256((source/'scene.blend').read_bytes()).hexdigest(),
        exit_code=code,API_calls=0,GT_read=False,new_robot_episode=False,full_asset_accepted=False,scope=__doc__)
    if code==0:
        import numpy as np
        from geometry.local_surface import surface_signature
        import trimesh
        old=trimesh.load(source/'mesh.ply',force='mesh',process=False)
        new=trimesh.load(out/'mesh.ply',force='mesh',process=False)
        report['geometry_unchanged']=surface_signature(old.vertices,old.faces)==surface_signature(new.vertices,new.faces)
        if not report['geometry_unchanged']:raise RuntimeError('Export replay unexpectedly changed geometry')
        report['texture']=json.loads((out/'texture_report.json').read_text())
        metadata=dict(accepted_execution=1,source_asset=str(source),export_only=True,
            model_review_reexecuted=False,full_asset_accepted=False,quality_status='source_quality_verdict_retained_unresolved')
        (out/'metadata.json').write_text(json.dumps(metadata,indent=2))
        for name in ('measurement_points.npz','measurement_evidence.json'):
            if (source/name).exists():shutil.copy2(source/name,out/name)
    (out/'report.json').write_text(json.dumps(report,indent=2))
    (out/'status.json').write_text(json.dumps(dict(state='completed' if code==0 else 'failed')))
    retire_execution_copy(out)
    print(json.dumps({k:v for k,v in report.items() if k!='texture'},indent=2))
    return code


if __name__=='__main__':raise SystemExit(main())
