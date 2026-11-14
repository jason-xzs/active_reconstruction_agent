"""Expose conditional C2 view scores to the physical action Agent.

Only the latest unchanged scene/evidence hypothesis may be reused. Predictions
never read future images or target assets and do not authorize motion or success.
"""
import hashlib
import json
from pathlib import Path
import numpy as np


def rank_online_local_edits(model_dir, records, candidates):
    import trimesh
    from geometry.model_ray_visibility import ModelRayVisibility
    from geometry.local_edit_evidence import candidate_jacobian
    from motion.edit_conditioned_views import rank_edit_views
    from sensing.vision_geometry import transform
    root = Path(model_dir)
    base = dict(status='no_current_acquisition_hypothesis', hypotheses=[], GT_read=False,
        future_images_opened=False, motion_authorized=False, quality_accepted=False,
        scope='Experimental model-surface information proxy for a declared local edit. '
              'Camera poses and direct-move durations are predictions; unknown geometry, '
              'future robot occlusion, route detours and correspondence bias are not modeled. '
              'The Agent still selects; all existing motion/registration/quality gates remain.')
    paths = sorted((root/'local_depth_edits').glob('*.json'), key=lambda p:p.stat().st_mtime, reverse=True)
    if not paths or not (root/'scene.blend').is_file() or not (root/'mesh.ply').is_file():
        return base
    scene_hash = hashlib.sha256((root/'scene.blend').read_bytes()).hexdigest()
    mesh_hash = hashlib.sha256((root/'mesh.ply').read_bytes()).hexdigest()
    keys = {tuple((r['step'], r['camera'])) for r in records}
    plans = []
    for path in paths:
        plan = json.loads(path.read_text())
        if (plan.get('action') != 'acquire' or plan.get('source_scene_sha256') != scene_hash
                or plan.get('source_mesh_sha256') != mesh_hash
                or {tuple(k) for k in plan['record_keys']} != keys):
            continue
        if hashlib.sha256(Path(plan['path']).read_bytes()).hexdigest() != plan['sha256']:
            raise ValueError('Local edit evidence changed after proposal')
        plans.append(plan)
        # One latest hypothesis avoids silently adding contradictory/duplicate
        # operations into a combined utility without an explicit model choice.
        break
    if not plans:
        return base
    mesh = trimesh.load(root/'mesh.ply', force='mesh', process=False)
    visibility = ModelRayVisibility(mesh.vertices, mesh.faces)
    observed_poses=[np.linalg.inv(transform(r['object_pos_xyz'],r['object_quat_wxyz']))@
        transform(r['camera_pos_xyz'],r['camera_quat_wxyz']) for r in records]
    for plan in plans:
        with np.load(plan['path'], allow_pickle=False) as data:
            rows=[]
            for candidate in candidates:
                pose=np.asarray(candidate['camera_pose_object'])
                duplicate=any(np.linalg.norm(pose[:3,3]-old[:3,3])<.005 and
                    np.degrees(np.arccos(np.clip((np.trace(pose[:3,:3].T@old[:3,:3])-1)/2,-1,1)))<3.
                    for old in observed_poses)
                j=candidate_jacobian(data['points'],data['normals'],data['field'],plan['control_range_m'],
                    candidate['camera_pose_object'],candidate['intrinsics'],candidate['image_size_wh'],visibility)
                rows.append(dict(name=candidate['candidate_id'],jacobian=j,
                    feasible=len(j)>=20 and not duplicate,cost_seconds=candidate['predicted_direct_motion_seconds']))
            ranking=rank_edit_views(data['current_jacobian'],rows,data['surface_jacobian'],feature_sigma=.001)
        base['hypotheses'].append(dict(plan_id=plan['plan_id'],reason=plan['reason'],
            hypothesis_reason=plan['hypothesis_reason'],
            object_name=plan['object_name'],center_object_m=plan['center_object_m'],
            radius_m=plan['radius_m'],current_decision=plan['action'],ranking=ranking))
    base['duplicate_pose_rule']='No additional independent information credited within 5 mm / 3 degrees of an acquired optical pose; original feasible action remains available to the Agent.'
    base['status']='ranked_current_local_hypothesis'
    return base


def attach_edit_scores(options, report):
    """Return new option dictionaries; never force selection or drop a view."""
    hypotheses=report.get('hypotheses',[])
    if not hypotheses:
        return [dict(o) for o in options]
    hypothesis=hypotheses[0]
    rows={r['name']:r for r in hypothesis['ranking']['candidates']}
    result=[]
    for option in options:
        row=dict(option);score=rows.get(option['candidate_id'])
        if score:
            row['local_edit_information']=dict(hypothesis_id=hypothesis['plan_id'],
                **{k:v for k,v in score.items() if k!='name'},
                conditional_proxy=True,actual_gain_measured=False)
        result.append(row)
    return result
