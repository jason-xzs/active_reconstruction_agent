"""Post-freeze per-part visible surface coverage; never a part-discovery score.

Reference identities are used only here. A monolithic prediction can cover a
part's surface without reconstructing it as a separately editable component.
"""
from _bootstrap import ROOT
import argparse,json,hashlib
from pathlib import Path
import numpy as np,trimesh
from evaluate_parts import obj_parts
from evaluate_triangle_distance import metrics
from geometry.model_ray_visibility import ModelRayVisibility


def part_surface_coverage(prediction,reference,views,samples=1024,tolerance_m=.002):
    combined=trimesh.util.concatenate(list(reference.values()));rays=ModelRayVisibility(combined.vertices,combined.faces);rows=[]
    for name,mesh in reference.items():
        points,faces=trimesh.sample.sample_surface(mesh,samples,seed=13);visible=np.zeros(samples,bool)
        for v in views:
            eye=np.array(v['camera_position_object']);pc=(points-eye)@np.array(v['camera_rotation_ros_to_object']);k=np.array(v['intrinsics']);uv=pc[:,:2]/np.maximum(pc[:,2,None],1e-12)*k[:2]+k[2:];direction=eye-points;direction/=np.maximum(np.linalg.norm(direction,axis=1,keepdims=True),1e-12)
            eligible=(pc[:,2]>.005)&(uv[:,0]>=0)&(uv[:,0]<v['width'])&(uv[:,1]>=0)&(uv[:,1]<v['height'])&((mesh.face_normals[faces]*direction).sum(1)>.1)&~visible
            ids=np.flatnonzero(eligible);visible[ids]=rays.visible(eye,points[ids])
        enough=int(visible.sum())>=32
        distance=trimesh.proximity.closest_point(prediction,points[visible])[1] if enough else np.array([])
        recall=float((distance<=tolerance_m).mean()) if enough else None
        rows.append(dict(reference_part=name,visible_samples=int(visible.sum()),visible_fraction=float(visible.mean()),evaluable=enough,visible_surface_recall_2mm=recall,visible_mean_mm=float(distance.mean()*1000) if enough else None,surface_coverage_pass=bool(enough and recall>=.8),independent_predicted_part_identity=False))
    return dict(parts=rows,reference_parts=len(reference),visible_evaluable_parts=sum(r['evaluable'] for r in rows),surface_covered_parts=sum(r['surface_coverage_pass'] for r in rows),separate_editable_parts_demonstrated=False,tolerance_m=tolerance_m,minimum_recall=.8,samples_per_part=samples,scope='Reference-part surface recall against whole prediction. No inferred semantic segmentation or editable part completeness. Globally hidden parts are unassessed, not passed.')


def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--output',type=Path,required=True);a=p.parse_args();out=a.output.resolve();rows=[]
    for case,target in [('assembly_a','rotary_fixture'),('assembly_b','bearing_bridge')]:
        d=out/case;views=json.loads((d/'inputs_all/cameras.json').read_text())['views'];frozen=[]
        for method in ['colmap','da3','visual_hull']:
            path=d/method;meta=json.loads((path/'metadata.json').read_text());
            if meta['episode_status']=='completed':frozen.append((method,path,hashlib.sha256((path/'mesh.ply').read_bytes()).hexdigest()))
            else:rows.append(dict(case=case,method=method,state='failed',details=meta))
        # Every predicted mesh is frozen before target geometry is opened.
        reference=obj_parts(ROOT/'assets'/target/'model.obj');gt=trimesh.util.concatenate(list(reference.values()))
        for method,path,digest in frozen:
            pred=trimesh.load(path/'mesh.ply',process=False);full=metrics(pred,gt);parts=part_surface_coverage(pred,reference,views)
            row=dict(case=case,method=method,state='completed',prediction_sha256=digest,full_surface=full,component_surface_coverage=parts,API_calls=0,GT_geometry_used_for_generation=False,known_static_fixture_calibration=True,GT_pose_used_for_generation=True,GT_geometry_evaluation_only=True,reference_target=target)
            (path/'completeness_evaluation.json').write_text(json.dumps(row,indent=2));rows.append(row);print(case,method,full['symmetric_distance_mm']['mean'],parts['surface_covered_parts'],parts['visible_evaluable_parts'],flush=True)
    (out/'heldout_completeness.json').write_text(json.dumps(dict(rows=rows,formal_benchmark=False,new_robot_episodes=0,API_calls=0,scope='Two previously unmodeled development fixtures; frozen six RGB inputs and parameters. Eight fixed evaluation views include two held-out views. Not an unseen autonomous Agent reconstruction success rate.'),indent=2))


if __name__=='__main__':main()
