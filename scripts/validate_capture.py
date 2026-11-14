"""Validate a recorded three-camera real episode before offline reconstruction."""
from _bootstrap import ROOT
import argparse,json
from pathlib import Path
import numpy as np
from PIL import Image
from reconstruction import load_observations


def validate(source,max_skew_s=.03,sensor_mode="top_rgbd"):
    records=load_observations(Path(source)/'observations.jsonl');errors=[];groups={}
    expected={'top','wrist_left','wrist_right'}
    for i,r in enumerate(records):
        try:
            if r['camera'] not in expected:raise ValueError('Use top/wrist_left/wrist_right camera IDs')
            if not isinstance(r['step'],int) or r['step']<0:raise ValueError('step must be a non-negative capture index')
            if not np.isfinite(r['timestamp_s']):raise ValueError('Missing synchronized timestamp')
            group=groups.setdefault(r['step'],{})
            if r['camera'] in group:raise ValueError('Duplicate camera in capture group')
            group[r['camera']]=r['timestamp_s']
            rgb=np.asarray(Image.open(r['rgb']).convert('RGB'));mask=np.load(r['mask_npy'])
            if mask.shape!=rgb.shape[:2]:raise ValueError('Mask must be aligned with rectified RGB')
            if not mask.any() and r.get('target_visible',True):raise ValueError('Visible target needs a nonempty predicted mask')
            if sensor_mode=='rgbd' or (r['camera']=='top' and sensor_mode=='top_rgbd'):
                if not r.get('depth_npy'):raise ValueError('Top camera requires measured depth in metres')
                d=np.load(r['depth_npy'])
                if d.shape!=mask.shape or not np.issubdtype(d.dtype,np.floating):raise ValueError('Top depth must be RGB-aligned floating-point metres')
                if mask.any() and not (np.isfinite(d)&(d>0)&mask.astype(bool)).any():raise ValueError('Top target has no valid measured depth')
            elif r.get('depth_npy'):raise ValueError('RGB camera must use depth_npy=null; do not fabricate or copy depth')
            for key,n in [('camera_pos_xyz',3),('object_pos_xyz',3),('camera_quat_wxyz',4),('object_quat_wxyz',4),('intrinsics',4)]:
                a=np.asarray(r[key],dtype=float)
                if a.shape!=(n,) or not np.isfinite(a).all():raise ValueError('Invalid '+key)
                if 'quat' in key and abs(np.linalg.norm(a)-1)>.001:raise ValueError('Quaternion must be unit wxyz')
            if min(r['intrinsics'][:2])<=0:raise ValueError('Invalid focal length')
            if r.get('object_pose_source') not in ('visual_tracking','visually_validated_hand_prior','calibrated_multiview_initialization'):raise ValueError('Need measured object pose provenance; simulator/oracle pose is not a real-data substitute')
            if r.get('tracking_valid') is not True or not 0<float(r.get('tracking_confidence',0))<=1:raise ValueError('Invalid or lost object tracking')
            if not r.get('mask_source') or 'simulator' in r['mask_source'] or 'renderer' in r['mask_source']:raise ValueError('Need real segmentation mask provenance')
        except (KeyError,ValueError,TypeError,OSError) as exc:errors.append({'record':i,'issue':str(exc)[:180]})
    for step,group in groups.items():
        if set(group)!=expected:errors.append({'capture':step,'issue':'A synchronized group must contain all three cameras'})
        elif max(group.values())-min(group.values())>max_skew_s:errors.append({'capture':step,'issue':'Camera timestamp skew exceeds threshold'})
    if not records:errors.append({'issue':'No observations'})
    return {'valid':not errors,'records':len(records),'capture_groups':len(groups),'errors':errors,
        'scope':'File/shape/provenance checks only; calibration accuracy and tracking quality require physical measurement. No robot command or API request is sent.'}


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--source',type=Path,required=True);p.add_argument('--max-skew-ms',type=float,default=30)
    p.add_argument('--sensor-mode',choices=('top_rgbd','rgb','rgbd'),default='top_rgbd')
    a=p.parse_args()
    if a.max_skew_ms<=0:p.error('max skew must be positive')
    try:report=validate(a.source,a.max_skew_ms/1000,a.sensor_mode)
    except (OSError,ValueError,TypeError):raise SystemExit('Cannot read observation records')
    print(json.dumps(report,ensure_ascii=False,indent=2));raise SystemExit(0 if report['valid'] else 2)
