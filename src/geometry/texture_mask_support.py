"""Recover measured photo support without changing reconstruction geometry."""
from pathlib import Path
import numpy as np
from geometry.native_photo_patch import restore_local_measured_mask
from geometry.rgb_texture_selection import texture_observation_allowed
from sensing.measurement_validity import depth_pose_rejected


def repair_texture_masks(data, records, rays, robot_visibility, output):
    """Use raw masks before erosion; never expand an explicit photo rectangle.

    The data tuple is the calibrated texture baker's RGB/depth/mask/K/pose
    record. Generated geometry is conditional support, not a pose validator.
    """
    result = list(data); reports = []
    folder = Path(output) / 'measured_mask_support'; folder.mkdir(exist_ok=True)
    for i, (row, record, robot) in enumerate(zip(data, records, robot_visibility)):
        if row[1] is None or not texture_observation_allowed(record) or depth_pose_rejected(record):
            reports.append(dict(observation_index=i, added_pixels=0, skipped='no approved measured depth'))
            continue
        rgb, depth, _, intrinsics, tc, rc, to, ro, *_ = row
        mask = np.load(record['mask_npy'], allow_pickle=False).astype(bool)
        h, w = mask.shape
        transform = np.eye(4); transform[:3, :3] = ro.T @ rc; transform[:3, 3] = (tc-to) @ ro
        veto = (lambda points: robot.unoccluded(tc, points @ ro.T + to)) if robot is not None else None
        box = record.get('texture_roi_xyxy', [0, 0, w, h])
        restored, report = restore_local_measured_mask(mask, depth, box, intrinsics,
            transform, rays.first_hit_distance, veto)
        if report['added_pixels']:
            path = folder / f'{i:04d}.npy'; np.save(path, restored)
            report['derived_mask'] = str(path.resolve())
        # Retain the original one-pixel interpolation guard after repair.
        interior = restored.copy()
        interior[1:] &= restored[:-1]; interior[:-1] &= restored[1:]
        interior[:, 1:] &= restored[:, :-1]; interior[:, :-1] &= restored[:, 1:]
        result[i] = (*row[:2], interior, *row[3:])
        reports.append(dict(observation_index=i, robot_veto=robot is not None, **report))
    return result, dict(views=reports, added_pixels=sum(r['added_pixels'] for r in reports),
        geometry_modified=False, source_masks_modified=False, GT_used=False,
        scope='Connected acquired pixels with first generated-surface/depth agreement <=1 mm; robot veto when available, followed by the original interpolation guard. Conditional texture support, not pose or asset acceptance.')
