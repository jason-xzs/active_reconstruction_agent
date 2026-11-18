"""Bounded local XYZ proposal from static diagnostic RGB-D, no target access."""
from _bootstrap import ROOT
import argparse,json,hashlib
from pathlib import Path
import numpy as np,trimesh
from scipy.ndimage import binary_erosion
from sensing.vision_geometry import transform
from geometry.measurement_geometry import fit_depth_surface
from runtime.result_paths import resolve_artifact,resolve_record_paths


def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--source',type=Path,required=True);p.add_argument('--observations',type=Path,required=True);p.add_argument('--camera-plan',type=Path,required=True);p.add_argument('--output',type=Path,required=True);p.add_argument('--radius-m',type=float,default=.035);p.add_argument('--training-views',type=int,nargs='+',default=[0,3,4,7]);a=p.parse_args();a.output.mkdir(exist_ok=False)
    a.source=resolve_artifact(a.source);a.observations=resolve_artifact(a.observations);a.camera_plan=resolve_artifact(a.camera_plan)
    plan=json.loads(a.camera_plan.read_text())
    center_source='target_from_acquired_depth' if 'target_from_acquired_depth' in plan else 'target_from_generated_unsupported_surface'
    center=np.array(plan[center_source]);records=[resolve_record_paths(r,a.observations.parent) for r in json.loads(a.observations.read_text())];groups=[[],[]];normals=[[],[]]
    if not set(a.training_views)<set(range(len(records))):raise ValueError('Need separate nonempty training and held-out camera sets')
    for i,r in enumerate(records):
        depth=np.load(r['depth_npy']);mask=np.load(r['mask_npy']);fx,fy,cx,cy=r['intrinsics'];y,x=np.indices(depth.shape);z=np.where(np.isfinite(depth),depth,0.);pc=np.stack([(x-cx)*z/fx,(y-cy)*z/fy,z],-1)
        dx=np.roll(pc,-1,1)-np.roll(pc,1,1);dy=np.roll(pc,-1,0)-np.roll(pc,1,0);n=np.cross(dx,dy);length=np.linalg.norm(n,axis=-1);n/=np.maximum(length[...,None],1e-12);n[(n*pc).sum(-1)>0]*=-1
        edge=np.maximum.reduce([abs(np.roll(z,j,k)-z) for j,k in [(1,0),(-1,0),(1,1),(-1,1)]])
        valid=binary_erosion(mask,iterations=2)&(length>1e-10)&(edge<.005)&(x%4==0)&(y%4==0)
        t=np.linalg.inv(transform(r['object_pos_xyz'],r['object_quat_wxyz']))@transform(r['camera_pos_xyz'],r['camera_quat_wxyz']);point=pc[valid]@t[:3,:3].T+t[:3,3];normal=n[valid]@t[:3,:3].T
        near=np.linalg.norm(point-center,axis=1)<a.radius_m;g=0 if i in a.training_views else 1;groups[g].append(point[near]);normals[g].append(normal[near])
    train,held=[np.concatenate(g) for g in groups];tn,hn=[np.concatenate(g) for g in normals]
    mesh=trimesh.load(a.source/'mesh.ply',process=False);editable=np.linalg.norm(mesh.vertices-center,axis=1)<a.radius_m
    candidate,report=fit_depth_surface(mesh.vertices,mesh.faces,train,tn,held,hn,editable_vertices=editable,max_displacement=.003)
    np.savez_compressed(a.output/'vertex_proposal.npz',original=mesh.vertices,candidate=candidate,faces=mesh.faces,editable=editable)
    report.update(source=str(a.source.resolve()),observations_sha256=hashlib.sha256(a.observations.read_bytes()).hexdigest(),camera_plan_sha256=hashlib.sha256(a.camera_plan.read_bytes()).hexdigest(),training_view_ids=a.training_views,heldout_view_ids=[i for i in range(len(records)) if i not in a.training_views],region_center=center.tolist(),region_center_source=center_source,region_radius_m=a.radius_m,API_calls=0,static_extra_observations=True,manual_ROI_inherited=True)
    (a.output/'fit.json').write_text(json.dumps(report,indent=2));print(json.dumps(report),flush=True)
    if report['candidate_accepted']:trimesh.Trimesh(candidate,mesh.faces,process=False).export(a.output/'mesh.ply')


if __name__=='__main__':main()
