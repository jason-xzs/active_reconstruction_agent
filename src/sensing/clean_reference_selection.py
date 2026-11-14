"""Exclude RGB-reported robot occlusion from negative silhouette constraints."""
import json
from pathlib import Path
import numpy as np
from scipy.spatial.transform import Rotation
from sensing.vision_geometry import transform


def silhouette_mask_rejection(mask):
    """Match the visual hull's conservative full-outline requirements."""
    if mask.ndim!=2 or not mask.size:return 'invalid_mask_shape'
    if np.count_nonzero(mask)<40:return 'empty_or_too_small_foreground'
    if np.count_nonzero(mask)/mask.size>.65:return 'foreground_too_large'
    if any((mask[0].any(),mask[-1].any(),mask[:,0].any(),mask[:,-1].any())):
        return 'foreground_truncated_at_image_border'
    return None


def poisson_clean_constraints(records,keys):
    """A frozen clean key is a candidate, not proof of a valid full silhouette."""
    accepted=[];rejected=[]
    for r in records:
        if (r['step'],r['camera']) not in keys:continue
        reason=None
        if r.get('phase')!='pregrasp':reason='not_clean_pregrasp'
        elif not r.get('tracking_valid'):reason='invalid_visual_pose'
        elif r.get('target_visible') is False:reason='target_not_visible'
        if reason is None:
            mask=np.load(r['mask_npy'],allow_pickle=False).astype(bool)
            reason=silhouette_mask_rejection(mask)
        if reason:rejected.append({'step':r['step'],'camera':r['camera'],'reason':reason})
        else:accepted.append((r,mask))
    return accepted,rejected


def registered_part_views(protocol):
    """Dense stereo support alone cannot validate a held part's metric pose."""
    support={(r['step'],r['camera']):r for r in protocol.get('per_view_stereo_support',[])}
    accepted=[];rejected=[]
    for record in protocol.get('records',[]):
        if record.get('phase')!='held':continue
        source=record.get('source_record',{});validation=source.get('RGB_pose_validation',{})
        reason=None
        if validation.get('independent_holdout_pass') is not True:reason='held_pose_has_no_independent_RGB_validation'
        elif support.get((record['step'],record['camera']),{}).get('stereo_supported_mask_fraction',0)<.4:
            reason='insufficient_RGB_stereo_support'
        if reason:rejected.append({'step':record['step'],'camera':record['camera'],'reason':reason})
        else:accepted.append(record)
    return accepted,rejected


def clean_reference_keys(records,grounding_directory):
    occluded=set()
    for path in sorted(Path(grounding_directory).glob('grounding_*.json')):
        report=json.loads(path.read_text());cameras=report['result']['cameras']
        order=report.get('camera_ids')
        if order is None:order=json.JSONDecoder().raw_decode(report['prompt'].split('Camera order: ',1)[1])[0]
        for image,camera_id in zip(report['images'],order):
            camera=cameras[camera_id]
            if camera.get('occluded_by_robot'):occluded.add(str(Path(image).resolve()))
    pregrasp=[r for r in records if r.get('phase')=='pregrasp']
    blockers=[r for r in pregrasp if r.get('occluded_by_robot') or str(Path(r['rgb']).resolve()) in occluded]
    keys=[];audit=[]
    for r in pregrasp:
        reason=None
        for blocked in blockers:
            if r['camera']!=blocked['camera']:continue
            a=transform(r['camera_pos_xyz'],r['camera_quat_wxyz']);b=transform(blocked['camera_pos_xyz'],blocked['camera_quat_wxyz'])
            if np.linalg.norm(a[:3,3]-b[:3,3])<.0005 and Rotation.from_matrix(a[:3,:3].T@b[:3,:3]).magnitude()<.002:
                reason='RGB agent reported robot occlusion at this unchanged pregrasp camera';break
        if reason is None:keys.append((r['step'],r['camera']))
        audit.append({'step':r['step'],'camera':r['camera'],'hard_silhouette_allowed':reason is None,'rejection_reason':reason})
    return sorted(set(keys)),audit
