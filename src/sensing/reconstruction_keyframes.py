"""Causal keyframes from independently registered single-camera observations."""
import numpy as np
from sensing.vision_geometry import transform


class ReconstructionKeyframes:
    def __init__(self,min_angle_deg=7.5,max_frames=32,detail_ratio=1.5):
        if not 0<min_angle_deg<180 or max_frames<1 or detail_ratio<=1:raise ValueError('Invalid keyframe limits')
        self.min_angle_deg=min_angle_deg;self.max_frames=max_frames;self.detail_ratio=detail_ratio
        self.frames=[]

    def consider(self,record,mask_pixels):
        if record.get('registration_valid') is not True or record.get('tracking_valid') is not True:
            return False,{'reason':'registration_not_valid'}
        if mask_pixels<120:return False,{'reason':'insufficient_foreground'}
        local=np.linalg.inv(transform(record['object_pos_xyz'],record['object_quat_wxyz']))@transform(record['camera_pos_xyz'],record['camera_quat_wxyz'])
        eye=local[:3,3];distance=float(np.linalg.norm(eye))
        if not np.isfinite(distance) or distance<.01:raise ValueError('Invalid camera-object distance')
        direction=eye/distance
        if len(self.frames)>=self.max_frames:return False,{'reason':'keyframe_budget_exhausted'}
        angle=180.;detail=1.
        if self.frames:
            dots=np.array([f['direction']@direction for f in self.frames])
            angles=np.degrees(np.arccos(np.clip(dots,-1,1)))
            angle=float(angles.min());near=angles<self.min_angle_deg
            detail=mask_pixels/max(f['mask_pixels'] for f,n in zip(self.frames,near) if n) if near.any() else 1.
        keep=not self.frames or angle>=self.min_angle_deg or detail>=self.detail_ratio
        audit=dict(reason='new_view_or_detail' if keep else 'redundant_registered_view',
            nearest_view_angle_deg=angle,foreground_detail_ratio=float(detail),GT_read=False)
        if keep:self.frames.append(dict(direction=direction,mask_pixels=int(mask_pixels),step=record['step']))
        return bool(keep),audit
