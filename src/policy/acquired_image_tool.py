"""On-demand native image/depth evidence from already accepted RGB-D records.

Observation indices are separate from the smaller calibrated review-view IDs.
No simulator target state, future frames or generated geometry is read.
"""
import hashlib
import json
from pathlib import Path

import numpy as np
from PIL import Image
from sensing.vision_geometry import transform
from sensing.measured_depth import measurement_pose_allowed


def available_records(calibration):
    return calibration.get('measured_completion_observations', calibration.get('color_observations', []))


def acquisition_catalog(calibration):
    selected = {(v.get('capture_index'), v.get('source_camera')): v['id'] for v in calibration['views']}
    result=[]
    for index, row in enumerate(available_records(calibration)):
        local=np.linalg.inv(transform(row['object_pos_xyz'],row['object_quat_wxyz'])) @ transform(row['camera_pos_xyz'],row['camera_quat_wxyz'])
        pos=local[:3,3]
        result.append(dict(observation_index=index,step=row.get('step'),phase=row.get('phase'),
            review_view_id=selected.get((row.get('step'),row.get('camera'))),
            camera_position_object_m=np.round(pos,5).tolist(),
            azimuth_deg=round(float(np.degrees(np.arctan2(pos[1],pos[0]))),1),
            elevation_deg=round(float(np.degrees(np.arctan2(pos[2],np.linalg.norm(pos[:2])))),1)))
    return result


def inspect_acquired_image(output, calibration, observation_index, roi_xyxy_1000):
    rows=available_records(calibration)
    if type(observation_index) is not int or not 0<=observation_index<len(rows):
        raise ValueError('Unknown accepted observation index')
    row=rows[observation_index]
    if row.get('registration_valid') is False or not measurement_pose_allowed(row):
        raise ValueError('Rejected registration cannot provide metric samples')
    roi=np.asarray(roi_xyxy_1000,float)
    if roi.shape!=(4,) or not np.isfinite(roi).all() or np.any(roi<0) or np.any(roi>1000) or np.any(roi[2:]<=roi[:2]):
        raise ValueError('Expected nonempty normalized full-raw-image rectangle')
    rgb=Image.open(row['rgb']).convert('RGB');width,height=rgb.size
    xy=roi*np.array([width,height,width,height])/1000
    box=np.r_[np.floor(xy[:2]),np.ceil(xy[2:])].astype(int)
    crop=rgb.crop(tuple(box));native_size=crop.size
    crop.thumbnail((1024,1024),Image.Resampling.LANCZOS)
    key=hashlib.sha256(json.dumps([row,roi.tolist()],sort_keys=True).encode()).hexdigest()[:20]
    out=Path(output)/'acquired_image_inspections'/key;out.mkdir(parents=True,exist_ok=True)
    path=out/'rgb.png';crop.save(path)
    samples=[]
    if row.get('depth_npy'):
        depth=np.load(row['depth_npy']);mask=np.load(row['mask_npy']).astype(bool)
        if depth.shape!=(height,width) or mask.shape!=depth.shape:raise ValueError('Unaligned acquired RGB-D arrays')
        # Native integer pixel samples: never interpolate depth across a label,
        # hand or silhouette boundary, and never infer an unmeasured surface.
        u,v=np.meshgrid(np.linspace(box[0],box[2]-1,9).round().astype(int),np.linspace(box[1],box[3]-1,9).round().astype(int))
        u,v=u.ravel(),v.ravel();z=depth[v,u]
        valid=mask[v,u]&np.isfinite(z)&(z>.03)
        u,v,z=u[valid],v[valid],z[valid]
        fx,fy,cx,cy=row['intrinsics']
        xyz=np.c_[(u-cx)*z/fx,(v-cy)*z/fy,z]
        local=np.linalg.inv(transform(row['object_pos_xyz'],row['object_quat_wxyz'])) @ transform(row['camera_pos_xyz'],row['camera_quat_wxyz'])
        xyz=xyz@local[:3,:3].T+local[:3,3]
        samples=[dict(raw_uv=[int(x),int(y)],xyz_object_m=np.round(p,7).tolist()) for x,y,p in zip(u,v,xyz)]
    report=dict(observation_index=observation_index,source_step=row.get('step'),phase=row.get('phase'),
        source_rgb_sha256=hashlib.sha256(Path(row['rgb']).read_bytes()).hexdigest(),
        full_raw_size_wh=[width,height],raw_crop_xyxy=box.tolist(),native_crop_size_wh=list(native_size),
        delivered_size_wh=list(crop.size),metric_samples=samples,GT_read=False,API_calls=0,
        scope='Existing acquired RGB crop with registered measured-depth samples. Not new acquisition, not semantic segmentation or target CAD. ROI uses full raw image coordinates; these indices are not review-view IDs. Pixel/depth precision does not certify pose or manufacturing membership.')
    (out/'report.json').write_text(json.dumps(report,indent=2))
    return {'text':[json.dumps(report)],'image':[str(path)]}
