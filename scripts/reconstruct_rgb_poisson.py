"""Independent oriented-RGB-point surface fusion, without sensor depth or GT."""
from _bootstrap import ROOT
from project_paths import WORKSPACE
import argparse,hashlib,json,os,subprocess,sys,time
from pathlib import Path
sys.path.insert(0,str(WORKSPACE/'omnisugar/software/geometry-deps'))
import cv2,numpy as np,trimesh
from scipy.spatial import cKDTree
from sensing.viga_observations import prepare_views
from sensing.vision_geometry import transform
from policy.viga_adapter import BLENDER


def main():
    p=argparse.ArgumentParser();p.add_argument('--source',type=Path,required=True);p.add_argument('--mvs',type=Path,required=True)
    p.add_argument('--output',type=Path,required=True);p.add_argument('--voxel',type=float,default=.0005);p.add_argument('--octree-depth',type=int,default=10)
    p.add_argument('--clip-silhouette',action='store_true');p.add_argument('--part-fit',type=Path,action='append',default=[])
    a=p.parse_args();source=a.source.resolve();mvs=a.mvs.resolve();out=a.output.resolve()
    started=time.monotonic()
    from geometry.rgb_poisson_geometry import reconstruct_poisson
    mesh,report=reconstruct_poisson(source,mvs,out,a.voxel,a.octree_depth,a.clip_silhouette,a.part_fit)
    protocol=json.loads((mvs/'protocol.json').read_text())
    keys={tuple(k) for k in json.loads((source/'snapshot.json').read_text())['clean_reference_keys']}
    mesh.export(out/'measured_mesh.ply')
    calibration=prepare_views(source,out,8)
    color_records=[dict(r['source_record'],clean_geometry_reference=(r['step'],r['camera']) in keys) for r in protocol['records']]
    calibration.update(appearance_mode='observed_rgb',texture_quality='protected_clean',color_observations=color_records,geometry_diagnostics=True)
    (out/'cameras.json').write_text(json.dumps(calibration,indent=2))
    (out/'build.py').write_text('import bpy\nbpy.ops.wm.ply_import(filepath='+repr(str(out/'measured_mesh.ply'))+')\nfor obj in bpy.context.scene.objects:\n    if obj.type=="MESH":\n        for face in obj.data.polygons: face.use_smooth=True\n')
    env={k:v for k,v in os.environ.items() if not any(x in k.upper() for x in ('KEY','TOKEN','SECRET','AUTH'))};env['LD_LIBRARY_PATH']=str(WORKSPACE/'omnisugar/envs/isaac/lib')
    with (out/'render.log').open('w') as log:subprocess.run([str(BLENDER),'--background','--factory-startup','--threads','4','--python-exit-code','2','--python',str(ROOT/'scripts/blender_viga_render.py'),'--',str(out/'build.py'),str(out/'renders'),str(out/'scene.blend'),str(out/'cameras.json')],env=env,stdout=log,stderr=log,check=True,timeout=900)
    report['elapsed_s']=time.monotonic()-started
    (out/'metadata.json').write_text(json.dumps(report,indent=2));print(json.dumps(report),flush=True)


if __name__=='__main__':main()
