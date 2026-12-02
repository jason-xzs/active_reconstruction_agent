"""Offline surface-loss attribution after predictions finish; never online input."""
from _bootstrap import ROOT
import argparse
import hashlib
import json
from pathlib import Path
import sys

import numpy as np
import trimesh
from project_paths import WORKSPACE
from geometry.model_ray_visibility import ModelRayVisibility
from sensing.vision_geometry import transform,project
from run_development_cohort import wait_status


def audit(case):
    metadata=json.loads((case/'ours/metadata.json').read_text())
    if metadata['episode_status'] not in ('completed','incomplete','failed'):
        raise ValueError('Prediction is not frozen')
    asset=Path(metadata['selected_asset'])
    records=json.loads((asset/'source_inputs.json').read_text())['records']
    report=json.loads((asset/'report.json').read_text())
    selected=json.loads((case/'source_selection.json').read_text());source=Path(selected['source'])
    captured=[json.loads(line) for line in (source/'observations.jsonl').read_text().splitlines()]
    captured=[captured[i] for i in selected['selected_record_indices']]
    if len(captured)!=len(records):raise ValueError('Source identities need explicit remapping')
    for a,b in zip(captured,records):
        if Path(a['depth_npy']).read_bytes()!=Path(b['depth_npy']).read_bytes():
            raise ValueError('Capture and generation depth differ')
    reference=trimesh.load(source/'gt_mesh.ply',force='mesh',process=False)
    points,faces=trimesh.sample.sample_surface(reference,20000,seed=1)
    normals=reference.face_normals[faces]
    rays=ModelRayVisibility(reference.vertices,reference.faces,engine='embree')
    names=('self_visible','depth_supported','mask_supported','accepted_view_mask_supported')
    unions={name:np.zeros(len(points),bool) for name in names}
    for i,(raw,record) in enumerate(zip(captured,records)):
        depth=np.load(record['depth_npy']);mask=np.load(record['mask_npy']).astype(bool)
        pose=transform(raw['object_pos_xyz'],raw['object_quat_wxyz'])
        eye=(np.asarray(raw['camera_pos_xyz'])-pose[:3,3])@pose[:3,:3]
        world=points@pose[:3,:3].T+pose[:3,3];uv,z=project(world,raw)
        xy=np.rint(uv).astype(int)
        valid=(z>.03)&(xy[:,0]>=0)&(xy[:,0]<depth.shape[1])&(xy[:,1]>=0)&(xy[:,1]<depth.shape[0])
        valid&=(normals*(eye-points)).sum(1)>0
        indices=np.flatnonzero(valid)
        hit=rays.first_hit_distance(eye,points[indices],extra_distance_m=.004)
        indices=indices[np.isfinite(hit)&(abs(hit-np.linalg.norm(points[indices]-eye,axis=1))<=.002)]
        unions['self_visible'][indices]=True
        measured=depth[xy[indices,1],xy[indices,0]]
        indices=indices[np.isfinite(measured)&(abs(measured-z[indices])<=.002)]
        unions['depth_supported'][indices]=True
        indices=indices[mask[xy[indices,1],xy[indices,0]]]
        unions['mask_supported'][indices]=True
        if i in report['fused_view_ids']:unions['accepted_view_mask_supported'][indices]=True
    sys.path.insert(0,str(WORKSPACE/'omnisugar/software/open3d-baseline-py311'))
    import open3d as o3d
    mesh_path=case/'evaluation/offline_evaluation/codex_aligned.ply'
    mesh=trimesh.load(mesh_path,force='mesh',process=False)
    scene=o3d.t.geometry.RaycastingScene()
    scene.add_triangles(o3d.core.Tensor(np.asarray(mesh.vertices,np.float32)),
        o3d.core.Tensor(np.asarray(mesh.faces,np.uint32)))
    distances=scene.compute_distance(o3d.core.Tensor(np.asarray(points,np.float32))).numpy()
    missing=distances>.002
    visible,depth,mask,accepted=[unions[name] for name in names]
    categories=dict(not_visible_from_photos=missing&~visible,
        visible_without_matching_depth=missing&visible&~depth,
        depth_present_but_mask_removed=missing&depth&~mask,
        retained_only_in_rejected_pose_views=missing&mask&~accepted,
        supported_by_accepted_input_but_missing_from_output=missing&accepted)
    assert np.array_equal(sum(v.astype(int) for v in categories.values()),missing.astype(int))
    return dict(object=case.name,views=len(records),accepted_views=len(report['fused_view_ids']),
        surface_fractions={name:float(value.mean()) for name,value in unions.items()},
        missing_surface_fraction=float(missing.mean()),
        missing_surface_categories={name:float(value.mean()) for name,value in categories.items()},
        GT_used=True,online_feedback_allowed=False,model_calls=0,
        reference_sha256=hashlib.sha256((source/'gt_mesh.ply').read_bytes()).hexdigest(),
        frozen_mesh_sha256=hashlib.sha256(mesh_path.read_bytes()).hexdigest(),
        source_input_manifest_sha256=hashlib.sha256((asset/'source_inputs.json').read_bytes()).hexdigest(),
        scope='Offline diagnostic on 20,000 area samples, seed 1, with true simulator poses only after generation. Two-millimetre ray/depth/surface tolerances; normal-facing self-visibility. Missing categories partition the full reference-surface fraction. Accepted-input losses can involve pose, crop, fusion or later modeling; this audit does not identify one of these alone. No new acceptance threshold.')


def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--root',type=Path,required=True)
    a=p.parse_args();root=a.root.resolve();rows=[]
    for obj in json.loads((root/'cohort.json').read_text())['objects']:
        case=root/obj['id'];state=wait_status(case/'evaluate_status.json',root/'evaluate_batch.json')
        if state['state']!='completed':raise ValueError('Repair evaluation before surface audit: '+str(case))
        out=case/'evaluation/surface_loss_audit.json'
        result=json.loads(out.read_text()) if out.exists() else audit(case)
        out.write_text(json.dumps(result,indent=2));rows.append(result)
        print(json.dumps({k:result[k] for k in ('object','missing_surface_fraction','missing_surface_categories')}),flush=True)
    (root/'surface_loss_audit.json').write_text(json.dumps(dict(objects=rows,total=len(rows)),indent=2))


if __name__=='__main__':main()
