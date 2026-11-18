"""Audit photo support on a generated surface and freeze diagnostic view proposals (no target GT)."""
from _bootstrap import ROOT
import argparse,json,hashlib
from pathlib import Path
import numpy as np,trimesh
from scipy.ndimage import binary_erosion
from runtime.result_paths import resolve_artifact,resolve_record_paths
from sensing.vision_geometry import transform
from geometry.model_ray_visibility import ModelRayVisibility
from geometry.robot_visibility import GripperVisibility
from geometry.rgb_texture_selection import measured_texture_support

def audit(mesh,records,n=12000):
    points,faces=trimesh.sample.sample_surface(mesh,n,seed=190);normal=mesh.face_normals[faces]
    rays=ModelRayVisibility(mesh.vertices,mesh.faces);count=np.zeros(n,int);close=np.zeros(n,int);best=np.zeros(n);rows=[]
    for index,r in enumerate(records):
        if r.get('registration_valid') is False or not r.get('depth_npy'):continue
        dep=np.load(r['depth_npy']);mask=binary_erosion(np.load(r['mask_npy']).astype(bool),iterations=1)
        obj=transform(r['object_pos_xyz'],r['object_quat_wxyz']);cam=transform(r['camera_pos_xyz'],r['camera_quat_wxyz']);local=np.linalg.inv(obj)@cam
        eye=local[:3,3];pc=(points-eye)@local[:3,:3];k=np.array(r['intrinsics']);uv=pc[:,:2]/np.maximum(pc[:,2,None],1e-9)*k[:2]+k[2:]
        toward=eye-points;toward/=np.maximum(np.linalg.norm(toward,axis=1,keepdims=True),1e-12);facing=(normal*toward).sum(1)
        valid=(pc[:,2]>.01)&(facing>=.3)&measured_texture_support(dep,mask,uv,pc[:,2]);ids=np.flatnonzero(valid)
        valid[ids]&=rays.visible(eye,points[ids]);ids=np.flatnonzero(valid)
        if r.get('robot_grippers') and len(ids):valid[ids]&=GripperVisibility(r).unoccluded(cam[:3,3],points[ids]@obj[:3,:3].T+obj[:3,3])
        count+=valid
        if r.get('robot_free_capture'):close+=valid
        resolution=k[0]*k[1]/np.maximum(pc[:,2]**2,1e-12)*np.maximum(facing,0);best=np.maximum(best,np.where(valid,resolution,0))
        rows.append(dict(source_index=index,camera=r['camera'],supported_samples=int(valid.sum())))
    return points,normal,count,close,best,rows

def main():
    p=argparse.ArgumentParser();p.add_argument('--source',type=Path,required=True);p.add_argument('--output',type=Path,required=True);a=p.parse_args()
    src=resolve_artifact(a.source);out=a.output.resolve();out.mkdir(parents=True,exist_ok=False)
    cp=resolve_artifact(src/'cameras.json');cal=json.loads(cp.read_text());records=[resolve_record_paths(r,cp.parent) for r in cal['color_observations']]
    mp=resolve_artifact(src/'mesh.ply');mesh=trimesh.load(mp,process=False);points,normals,count,close,best,rows=audit(mesh,records)
    rear=normals[:,2]<-.3;missing=rear&(count==0)
    if missing.sum()<20:missing=rear&(close==0)
    center=np.median(points[missing],axis=0)
    # Full rear region, not an ROI read from evaluation geometry or reference pixels.
    focus=np.median(points[rear],axis=0);views=[]
    for i,offset in enumerate(([0,0,-1],[.45,0,-1],[-.45,0,-1],[0,.5,-1],[0,-.5,-1])):
        direction=np.array(offset,float);direction/=np.linalg.norm(direction);eye=focus+direction*.17
        forward=(focus-eye)/np.linalg.norm(focus-eye);right=np.cross(forward,[0,1,0]);right/=np.linalg.norm(right);down=np.cross(forward,right);rot=np.c_[right,down,forward]
        views.append(dict(id=i,image=f'view_{i}.png',width=768,height=768,intrinsics=[960,960,383.5,383.5],camera_position_object=eye.tolist(),camera_rotation_ros_to_object=rot.tolist()))
    plan=dict(output=str(out/'capture'),name_prefix='back_support',acquisition_id='surface_support_planned_back_closeups',views=views,scope='Additional static diagnostic RGB-D views from generated rear surface, no robot reachability or autonomy claim',GT_read_for_planning=False,generated_mesh_sha256=hashlib.sha256(mp.read_bytes()).hexdigest(),focus_from_generated_rear=focus.tolist())
    (out/'camera_plan.json').write_text(json.dumps(plan,indent=2))
    np.savez_compressed(out/'samples.npz',points=points,normals=normals,support=count,closeup_support=close,best_resolution=best)
    report=dict(GT_read=False,samples=len(points),no_photo_support=int((count==0).sum()),rear_samples=int(rear.sum()),rear_without_support=int((rear&(count==0)).sum()),rear_without_closeup=int((rear&(close==0)).sum()),unsupported_rear_center=center.tolist(),source_rows=rows,notes='Depth/mask/first-hit/known-gripper tests retained; no relaxation of 2 mm threshold. Camera proposals are static diagnostics, not robot trajectories.')
    (out/'support.json').write_text(json.dumps(report,indent=2));print({k:v for k,v in report.items() if k!='source_rows'})
if __name__=='__main__':main()
