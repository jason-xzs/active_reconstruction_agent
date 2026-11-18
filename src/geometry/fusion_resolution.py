"""Resolve recorded TSDF resolution independently of pose/mask decisions."""
import math


def fusion_parameters(voxel_m=None, previous=None):
    previous=(previous or {}).get('surface_fusion_parameters',{})
    voxel=float(previous.get('voxel_m',.001) if voxel_m is None else voxel_m)
    if not math.isfinite(voxel) or not .00025 <= voxel <= .002:
        raise ValueError('voxel_m must be within 0.00025..0.002 metres')
    # Keep truncation fixed when testing spatial resolution. Reducing both can
    # erase useful surface support, as the independent factorial replay shows.
    trunc=max(float(previous.get('sdf_trunc_m',.004)),2*voxel)
    if not math.isfinite(trunc) or trunc <= voxel:
        raise ValueError('Invalid retained TSDF truncation')
    return dict(voxel_m=voxel,sdf_trunc_m=trunc)
