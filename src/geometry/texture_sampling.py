"""Choose texture sampling from acquired RGB-D pixel footprints, not GT."""
import numpy as np
from sensing.measurement_validity import depth_pose_rejected


def resolve_texture_spacing(records,requested=None):
    """Share one density default across planned and direct RGB-D tool calls."""
    if requested is not None:
        value=float(requested)
        if not np.isfinite(value) or not 1e-5<=value<=.002:raise ValueError('Invalid explicit texture spacing')
        return dict(atlas_texel_m=value,source='explicit_tool_argument',GT_read=False)
    if any(r.get('depth_npy') and not depth_pose_rejected(r) for r in records):
        return dict(measured_texture_spacing(records),source='measured_RGBD_default',GT_read=False)
    return dict(atlas_texel_m=None,source='no_registered_depth_for_metric_default',GT_read=False)


def measured_texture_spacing(records, indices=None):
    sources = []
    for index in range(len(records)) if indices is None else indices:
        row = records[index]
        if depth_pose_rejected(row) or not row.get('depth_npy'):
            continue
        depth = np.load(row['depth_npy'], allow_pickle=False)
        mask = np.load(row['mask_npy'], allow_pickle=False).astype(bool)
        focal = np.asarray(row['intrinsics'][:2], float)
        if (depth.ndim != 2 or depth.shape != mask.shape or focal.shape != (2,)
                or not np.isfinite(focal).all() or (focal <= 0).any()):
            raise ValueError('Invalid measured depth, mask or focal length')
        valid = mask & np.isfinite(depth) & (depth > .03)
        if not valid.any():
            continue
        sources.append(dict(observation_index=int(index),
            median_sensor_pixel_footprint_m=float(np.median(depth[valid])/focal.max())))
    if not sources:
        raise ValueError('No valid measured pixel footprint')
    requested = .5 * min(r['median_sensor_pixel_footprint_m'] for r in sources)
    return dict(atlas_texel_m=float(np.clip(requested, .0001, .0005)),
        requested_half_sensor_pixel_m=requested, source_footprints=sources,
        scope='Measured focal length/depth estimate, bounded to 0.1–0.5 mm. '
              'Existing 8192 atlas limit remains; no new geometric precision claim.')
