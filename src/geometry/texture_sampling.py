"""Choose texture sampling from acquired RGB-D pixel footprints, not GT."""
import numpy as np


def measured_texture_spacing(records, indices=None):
    sources = []
    for index in range(len(records)) if indices is None else indices:
        row = records[index]
        if row.get('registration_valid') is False or not row.get('depth_npy'):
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
