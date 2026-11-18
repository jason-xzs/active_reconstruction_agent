"""Reject repeated target evidence without camera poses or robot-state heuristics."""
import numpy as np
from PIL import Image


def repeated_target_view(candidate,previous):
    mask=np.load(candidate['mask_npy']).astype(bool);old=np.load(previous['mask_npy']).astype(bool)
    if mask.shape!=old.shape:return False
    overlap=mask&old;union=mask|old
    if overlap.sum()<100 or overlap.sum()/max(1,union.sum())<.97:return False
    depth=np.load(candidate['depth_npy']);old_depth=np.load(previous['depth_npy'])
    valid=overlap&np.isfinite(depth)&np.isfinite(old_depth)&(depth>0)&(old_depth>0)
    if valid.sum()<100 or np.quantile(abs(depth[valid]-old_depth[valid]),.95)>.0005:return False
    rgb=np.array(Image.open(candidate['rgb']).convert('RGB'),dtype=float)
    old_rgb=np.array(Image.open(previous['rgb']).convert('RGB'),dtype=float)
    return bool(np.quantile(abs(rgb[valid]-old_rgb[valid]),.95)<=2)
