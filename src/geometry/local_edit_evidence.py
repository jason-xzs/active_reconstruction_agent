"""A declared compact displacement fitted to existing registered depth only.

The edit family is deliberately small: a smooth bounded displacement, never
topology repair, a discovered physical component, or recovered hidden surface.
"""
import numpy as np
from scipy.optimize import lsq_linear
from scipy.spatial import cKDTree
from motion.edit_decision import decide_local_edit


def displacement_field(points, center, radius_m, directions):
    points, center, directions = map(lambda x: np.asarray(x, float), (points, center, directions))
    if (points.ndim != 2 or points.shape[1] != 3 or center.shape != (3,)
            or directions.ndim != 2 or directions.shape[1] != 3 or not 1 <= len(directions) <= 3
            or not np.isfinite(points).all() or not np.isfinite(center).all()
            or not np.isfinite(directions).all() or not .005 <= radius_m <= .04):
        raise ValueError('Invalid local displacement support')
    lengths = np.linalg.norm(directions, axis=1)
    if (lengths < 1e-8).any():
        raise ValueError('Edit directions must be nonzero')
    directions = directions / lengths[:, None]
    if np.linalg.matrix_rank(directions) < len(directions):
        raise ValueError('Edit directions must be independent')
    weight = np.maximum(0, 1 - np.sum((points-center)**2, axis=1) / radius_m**2)**2
    return weight[:, None, None] * directions.T[None, :, :]


def fit_local_displacement(points, normals, measured, measured_normals, field,
                           *, maximum_displacement_m=.002):
    """Freeze correspondence/support before fitting; no residual-based pruning.

    One sample per generated area point, matched to the nearest existing depth
    point. Current geometry provides only the support and normal alignment test.
    The original 0.5mm uncertainty / 0.75mm residual gates remain unchanged.
    """
    points, normals, measured, measured_normals, field = [np.asarray(x, float) for x in
        (points, normals, measured, measured_normals, field)]
    if (points.ndim != 2 or points.shape[1] != 3 or normals.shape != points.shape
            or measured.ndim != 2 or measured.shape[1] != 3 or measured_normals.shape != measured.shape
            or field.ndim != 3 or field.shape[:2] != points.shape or not 1 <= field.shape[2] <= 3
            or any(not np.isfinite(x).all() for x in (points, normals, measured, measured_normals, field))
            or not .0001 <= maximum_displacement_m <= .004):
        raise ValueError('Invalid local measured edit')
    affected = np.linalg.norm(field, axis=1).max(axis=1) > .01
    if affected.sum() < 20:
        raise ValueError('Too few area samples in the requested patch')
    ids = np.flatnonzero(affected)
    if len(measured):
        distance, matched = cKDTree(measured).query(points[ids])
        keep = (distance < .006) & (np.sum(normals[ids]*measured_normals[matched], axis=1) > .5)
        ids, matched = ids[keep], matched[keep]
    else:
        ids, matched = np.empty(0, int), np.empty(0, int)
    width = field.shape[2]
    # Each coefficient is bounded more tightly for multi-axis edits so the
    # Euclidean displacement cannot exceed the declared metric bound.
    control_range = maximum_displacement_m / np.sqrt(width)
    j = np.einsum('nc,ncd->nd', measured_normals[matched], field[ids]) * control_range
    residual = np.sum((points[ids]-measured[matched])*measured_normals[matched], axis=1)
    theta = np.zeros(width)
    if len(ids) >= 20:
        weights = np.ones(len(ids))
        for _ in range(5):
            fit = lsq_linear(j*weights[:, None], -residual*weights, bounds=(-1., 1.), tol=1e-10)
            theta = fit.x
            # Robust fitting does not change the support or evaluation metric.
            weights = np.sqrt(np.minimum(1., .001/np.maximum(np.abs(residual+j@theta), 1e-12)))
    before = float(np.sqrt(np.mean(residual**2))) if len(ids) else 0.
    after = float(np.sqrt(np.mean((residual+j@theta)**2))) if len(ids) else 0.
    surface = (field[affected]*control_range).reshape(-1, width)
    decision = decide_local_edit(j, surface, before, after,
        region_residuals=[dict(region='declared_patch', before_rmse_m=before, after_rmse_m=after)])
    if len(ids) < 20:
        decision.update(action='acquire', reason='Fewer than 20 measured samples support the declared patch')
    elif decision['action']=='edit_then_verify' and before<=.00075 and np.linalg.norm(theta*control_range)<.00005:
        decision.update(action='retain_then_verify',
            reason='Current depth already supports this local operation and its fitted displacement is below 0.05 mm; do not manufacture an edit or clear unrelated defects')
    return dict(**decision, parameter_delta_m=(theta*control_range).tolist(),
        control_range_m=control_range, measured_support_samples=len(ids), affected_area_samples=int(affected.sum()),
        maximum_displacement_m=maximum_displacement_m,
        GT_read=False, future_observations_read=False, quality_accepted=False), j, surface


def candidate_jacobian(points, normals, field, control_range_m, camera_pose, intrinsics, image_size, visibility):
    """Predict depth constraints from CURRENT mesh visibility, no future pixels.

    Robot occlusion, unknown surfaces and correspondence failures are not
    modeled here; physical checks and independent post-acquisition review remain.
    """
    points, normals, field = map(np.asarray, (points, normals, field))
    pose, k = np.asarray(camera_pose, float), np.asarray(intrinsics, float)
    if pose.shape != (4, 4) or k.shape != (4,) or not np.isfinite(pose).all() or not np.isfinite(k).all():
        raise ValueError('Invalid candidate camera')
    pc = (points-pose[:3, 3])@pose[:3, :3]
    toeye = pose[:3, 3]-points
    toeye /= np.maximum(np.linalg.norm(toeye, axis=1, keepdims=True), 1e-12)
    uv = pc[:, :2]/np.maximum(pc[:, 2, None], 1e-9)*k[:2]+k[2:]
    mask = ((pc[:, 2] > .03) & (np.sum(normals*toeye, axis=1) > .3)
            & (uv[:, 0] >= 0) & (uv[:, 0] < image_size[0])
            & (uv[:, 1] >= 0) & (uv[:, 1] < image_size[1])
            & (np.linalg.norm(field, axis=1).max(axis=1) > .01))
    ids = np.flatnonzero(mask)
    ids = ids[visibility.visible(pose[:3, 3], points[ids])]
    return np.einsum('nc,ncd->nd', normals[ids], field[ids])*control_range_m
