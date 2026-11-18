"""Offline hard-edge normal repair; preserves the retained asset's geometry."""
from _bootstrap import ROOT
import argparse, hashlib, json, os, shutil, subprocess
from pathlib import Path


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--source',type=Path,required=True)
    p.add_argument('--output',type=Path,required=True)
    a=p.parse_args();source=a.source.resolve();out=a.output.resolve()
    if out.exists():raise ValueError('Use a new output directory')
    (out/'inputs').mkdir(parents=True);(out/'renders').mkdir()
    cal=json.loads((source/'inputs/cameras.json').read_text())
    for v in cal['views']:
        if v.get('image') and not Path(v['image']).is_absolute():
            v['image']=str((source/'inputs'/v['image']).resolve())
    scene=out/'inputs/prior_scene.blend';shutil.copy2(source/'scene.blend',scene)
    cal.update(retained_scene={'filename':scene.name,'sha256':hashlib.sha256(scene.read_bytes()).hexdigest()},
               solid_tools=True,edit_contract={'stage':'appearance','preserve_geometry':True})
    (out/'inputs/cameras.json').write_text(json.dumps(cal,indent=2))
    code='import bpy\nfor obj in bpy.context.scene.objects:\n    if obj.type == "MESH" and any(p.use_smooth for p in obj.data.polygons):\n        solid_shading(obj)\n'
    (out/'accepted.py').write_text(code)
    blender=os.environ.get('BLENDER_BIN','/share/personal/xiangzishang/omnisugar/software/blender-4.5.3-linux-x64/blender')
    env=os.environ.copy();env['LD_LIBRARY_PATH']=os.environ.get('BLENDER_LIBRARY_PATH','/share/personal/xiangzishang/omnisugar/envs/isaac/lib')
    with (out/'blender.log').open('w') as log:
        subprocess.run([blender,'--background','--factory-startup','--threads','4','--python-exit-code','2',
            '--python',str(ROOT/'scripts/blender_viga_render.py'),'--',str(out/'accepted.py'),str(out/'renders'),
            str(out/'scene.blend'),str(out/'inputs/cameras.json')],env=env,stdout=log,stderr=subprocess.STDOUT,check=True)
    report=json.loads((out/'edit_contract.json').read_text())
    assert report['before_signature']==report['after_signature'] and report['accepted']
    (out/'metadata.json').write_text(json.dumps({'episode_status':'completed','source':str(source),
        'method':'hard-edge normal split','API_calls':0,'GT_used':False,'geometry_unchanged':True,
        'full_asset_accepted':False,'manual_development_repair':True},indent=2))
    print(json.dumps(report,indent=2))


if __name__=='__main__':main()
