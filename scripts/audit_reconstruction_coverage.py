"""Offline attribution of missing surfaces: aim, occlusion, masks and fusion.

Reference samples are evaluation-only; never feed this audit to a robot policy.
"""
from _bootstrap import ROOT
import argparse,json
from pathlib import Path
import numpy as np
import trimesh
from sensing.vision_geometry import transform,project
from geometry.model_ray_visibility import ModelRayVisibility


def audit(run,records,samples=12000):
    gt=trimesh.load(run/'gt_mesh.ply',force='mesh',process=False)
    points,faces=trimesh.sample.sample_surface(gt,samples,seed=7)
    normal=gt.face_normals[faces];back=normal[:,2]<-.5
    surface=ModelRayVisibility(gt.vertices,gt.faces,engine='embree')
    union={k:np.zeros(samples,bool) for k in ('in_frustum_facing','self_visible','depth_supported','mask_supported','hand_clear_supported')}
    per_view=[];directions=[];centre=gt.bounds.mean(axis=0)
    for r in records:
        depth=np.load(r['depth_npy']);mask=np.load(r['mask_npy']).astype(bool)
        pose=transform(r['object_pos_xyz'],r['object_quat_wxyz']);eye=(np.asarray(r['camera_pos_xyz'])-pose[:3,3])@pose[:3,:3]
        direction=eye-centre;direction/=np.linalg.norm(direction);directions.append(direction.tolist())
        world=points@pose[:3,:3].T+pose[:3,3];uv,z=project(world,r);xy=np.rint(uv).astype(int)
        valid=(z>.03)&(xy[:,0]>=0)&(xy[:,0]<depth.shape[1])&(xy[:,1]>=0)&(xy[:,1]<depth.shape[0])&((normal*(eye-points)).sum(1)>0)
        union['in_frustum_facing']|=valid;idx=np.flatnonzero(valid)
        hit=surface.first_hit_distance(eye,points[idx],extra_distance_m=.004)
        clear=np.isfinite(hit)&(np.abs(hit-np.linalg.norm(points[idx]-eye,axis=1))<.002)
        idx=idx[clear];visible=np.zeros(samples,bool);visible[idx]=True;union['self_visible']|=visible
        d=depth[xy[idx,1],xy[idx,0]];good=np.isfinite(d)&(np.abs(d-z[idx])<=.002)
        idx=idx[good];supported=np.zeros(samples,bool);supported[idx]=True;union['depth_supported']|=supported
        idx=idx[mask[xy[idx,1],xy[idx,0]]];supported=np.zeros(samples,bool);supported[idx]=True;union['mask_supported']|=supported
        if r.get('robot_grippers') and len(idx):
            from geometry.robot_visibility import GripperVisibility
            idx=idx[GripperVisibility(r).unoccluded(np.asarray(r['camera_pos_xyz']),world[idx])]
        supported=np.zeros(samples,bool);supported[idx]=True;union['hand_clear_supported']|=supported
        per_view.append({'step':r['step'],'camera':r['camera'],'new_supported_samples':int(supported.sum()),'direction':direction.tolist()})
    pred=trimesh.load(run/'mesh.ply',force='mesh',process=False)
    distances=np.concatenate([trimesh.proximity.closest_point(pred,p)[1] for p in np.array_split(points,20)])
    recovered=distances<=.002;observed=union['hand_clear_supported'];missing=~recovered
    stats={k:{'whole':float(v.mean()),'back':float(v[back].mean())} for k,v in union.items()}
    return {'views':len(records),'samples':samples,'coverage':stats,'GT_read':True,'online_feedback_allowed':False,
        'missing_reference_fraction':float(missing.mean()),'missing_but_observed_fraction':float((missing&observed).mean()),
        'missing_and_unobserved_fraction':float((missing&~observed).mean()),
        'back_views_with_cosine_over_05':sum(d[2]<-.5 for d in directions),
        'maximum_back_cosine':float(-np.array(directions)[:,2].min()),
        'per_view':per_view,'scope':'Area samples on reference geometry with estimated capture poses, 2 mm ray/depth/mesh tolerances. Normal-facing and self-visible unions distinguish missing directions from external occlusion/mask losses. Hand filtering is the actual reconstructor check; it does not model every robot link. Differences between unions are diagnostics, not an exhaustive causal sensor model.'}


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--output',type=Path,required=True);a=p.parse_args()
    cases={'robot':(ROOT/'outputs/teddy_rear_turn',ROOT/'outputs/teddy_rear_turn/observations.jsonl'),
           'ideal':(ROOT/'experiments/pami_revision/teddy_orbit',ROOT/'outputs/teddy_orbit_rgbd/observations.jsonl')}
    result={}
    for name,(run,source) in cases.items():
        rows=[json.loads(x) for x in source.read_text().splitlines()];result[name]=audit(run,rows)
        print(name,json.dumps({k:v for k,v in result[name].items() if k!='per_view'}),flush=True)
        a.output.write_text(json.dumps(result,indent=2))
