"""Prepare a separate scene-input wrapper for an accepted frozen vertex fit."""
from _bootstrap import ROOT
import argparse,hashlib,json,shutil
from pathlib import Path
import numpy as np,trimesh


def main():
    p=argparse.ArgumentParser(description=__doc__)
    for name in ['source','fit','output','plan-output']:p.add_argument('--'+name,type=Path,required=True)
    a=p.parse_args();source=a.source.resolve();out=a.output.resolve()
    fit=json.loads((a.fit/'fit.json').read_text())
    if not fit['candidate_accepted']:raise ValueError('Rejected geometry proposal')
    z=np.load(a.fit/'vertex_proposal.npz');mesh=trimesh.load(source/'mesh.ply',process=False)
    if not np.array_equal(mesh.vertices,z['original']) or not np.array_equal(mesh.faces,z['faces']):
        raise ValueError('Fit does not belong to this frozen source')
    cal=json.loads((source/'cameras.json').read_text());plan=cal.pop('texture_source_anchors');cal.pop('retained_scene',None)
    out.mkdir(parents=True,exist_ok=False)
    for view in cal['views']:
        for key in ['image','mask','raw_context']:
            if view.get(key):
                name=Path(view[key])
                if name.is_absolute() or '..' in name.parts:raise ValueError('Expected a local view')
                (out/name).parent.mkdir(parents=True,exist_ok=True);shutil.copy2(source/name,out/name)
    shutil.copy2(a.fit/'mesh.ply',out/'mesh.ply')
    (out/'cameras.json').write_text(json.dumps(cal,indent=2))
    meta=json.loads((source/'metadata.json').read_text());meta.update(framework='Bounded local measured-depth correction',source=str(source),geometry_unchanged=False,depth_fit=str((a.fit/'fit.json').resolve()))
    (out/'metadata.json').write_text(json.dumps(meta,indent=2))
    plan.update(mesh_sha256=hashlib.sha256((out/'mesh.ply').read_bytes()).hexdigest(),calibration_sha256=hashlib.sha256((out/'cameras.json').read_bytes()).hexdigest())
    a.plan_output.write_text(json.dumps(plan,indent=2))
    print('Prepared input wrapper; apply the vertex proposal to scene.blend before rebaking.',flush=True)


if __name__=='__main__':main()
