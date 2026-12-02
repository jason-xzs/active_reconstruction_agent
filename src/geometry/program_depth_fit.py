"""Fit dimensions of authored geometry to measured points, never to reference CAD.

This deliberately changes only three global scale parameters. It cannot repair
missing parts, holes or a wrong local profile. Camera poses remain estimates.
"""
from itertools import permutations, product
import numpy as np
from scipy.spatial import cKDTree
from scipy.spatial.transform import Rotation
from scipy.optimize import least_squares


def voxel_points(points, size=.001, limit=8000):
    points = np.asarray(points, dtype=float)
    if points.ndim != 2 or points.shape[1] != 3 or not np.isfinite(points).all():
        raise ValueError('Expected finite measured XYZ points')
    _, ids = np.unique(np.floor(points / size).astype(np.int64), axis=0, return_index=True)
    ids = np.sort(ids)
    if len(ids) > limit:
        ids = ids[np.linspace(0, len(ids)-1, limit, dtype=int)]
    return points[ids]


def trimmed(values, fraction):
    return np.sort(values)[:max(1, int(len(values)*fraction))]


def rigid_fit(source, target):
    a, b = source.mean(0), target.mean(0)
    u, _, vt = np.linalg.svd((source-a).T @ (target-b))
    fix = np.eye(3); fix[-1, -1] = np.linalg.det(vt.T @ u.T)
    rotation = vt.T @ fix @ u.T
    return rotation, b-rotation@a


def point_score(model, observed):
    """Fixed partial-overlap diagnostic, not the paper's GT metric."""
    forward = cKDTree(model).query(observed)[0]
    reverse = cKDTree(observed).query(model)[0]
    return dict(observed_to_model_mm=float(trimmed(forward, .9).mean()*1000),
                model_to_observed_mm=float(trimmed(reverse, .8).mean()*1000),
                balanced_mm=float((trimmed(forward, .9).mean()+trimmed(reverse, .8).mean())*500))


def fit_dimensions(model_points, observed_train, observed_check, *, scale_bounds=(.7, 1.4)):
    model = voxel_points(model_points, .0006)
    train = voxel_points(observed_train)
    check = voxel_points(observed_check)
    if min(len(model), len(train), len(check)) < 200:
        raise ValueError('Insufficient independent source points for dimension fitting')
    center = (model.min(0)+model.max(0))/2
    q = model-center
    if np.linalg.svd(train-train.mean(0), compute_uv=False)[1] < .001:
        raise ValueError('Observed geometry is effectively collinear')
    _, _, source_axes = np.linalg.svd(q-q.mean(0), full_matrices=False)
    _, _, target_axes = np.linalg.svd(train-train.mean(0), full_matrices=False)
    tree = cKDTree(train)

    def refine(rotation, translation, scale, allow_scale, rounds=18):
        for _ in range(rounds):
            moved = (q*scale) @ rotation.T + translation
            fd, fi = tree.query(moved)
            rd, ri = cKDTree(moved).query(train)
            fkeep = fd <= np.quantile(fd, .8)
            rkeep = rd <= np.quantile(rd, .9)
            source = np.concatenate([q[fkeep], q[ri[rkeep]]])
            target = np.concatenate([train[fi[fkeep]], train[rkeep]])
            if allow_scale:
                # The small scale prior discourages fitting noise in weakly
                # observed dimensions; bounds are fixed before any GT scoring.
                weights = np.r_[np.full(fkeep.sum(), np.sqrt(len(source)/(2*fkeep.sum()))),
                                np.full(rkeep.sum(), np.sqrt(len(source)/(2*rkeep.sum())))]
                def residual(parameters):
                    s = np.exp(parameters[:3]); r = Rotation.from_rotvec(parameters[3:6]).as_matrix()
                    error = ((source*s)@r.T+parameters[6:]-target)*weights[:, None]
                    return np.r_[error.ravel(), .001*np.sqrt(len(source))*parameters[:3]]
                start = np.r_[np.log(scale), Rotation.from_matrix(rotation).as_rotvec(), translation]
                low = np.r_[np.full(3, np.log(scale_bounds[0])), np.full(6, -np.inf)]
                high = np.r_[np.full(3, np.log(scale_bounds[1])), np.full(6, np.inf)]
                result = least_squares(residual, start, bounds=(low, high), loss='soft_l1',
                                       f_scale=.002, max_nfev=12)
                scale = np.exp(result.x[:3]); rotation = Rotation.from_rotvec(result.x[3:6]).as_matrix()
                translation = result.x[6:]
            else:
                rotation, translation = rigid_fit(source*scale, target)
        moved = (q*scale) @ rotation.T + translation
        return dict(rotation=rotation, translation=translation, scale=scale,
                    train=point_score(moved, train), check=point_score(moved, check))

    seeds = []
    for order in permutations(range(3)):
        for signs in product((-1, 1), repeat=3):
            permutation = np.eye(3)[:, order]*np.asarray(signs)[None, :]
            rotation = target_axes.T @ permutation @ source_axes
            if np.linalg.det(rotation) < .99:
                continue
            translation = train.mean(0)-rotation@q.mean(0)
            seeds.append(refine(rotation, translation, np.ones(3), False, 8))
    # Select using training depth only; independent pixels gate the final fit.
    seeds.sort(key=lambda r: r['train']['balanced_mm'])
    before = refine(seeds[0]['rotation'], seeds[0]['translation'], np.ones(3), False)
    candidates = [refine(s['rotation'], s['translation'], np.ones(3), True) for s in seeds[:3]]
    after = min(candidates, key=lambda r: r['train']['balanced_mm'])
    gain = before['check']['balanced_mm']-after['check']['balanced_mm']
    accepted = bool(gain > max(.05, .02*before['check']['balanced_mm']) and
                    after['check']['observed_to_model_mm'] <= before['check']['observed_to_model_mm'])
    def serial(row):
        return {key: value.tolist() if isinstance(value, np.ndarray) else value for key, value in row.items()}
    return dict(accepted=accepted, center_m=center.tolist(), before=serial(before), proposed=serial(after),
                applied_scale=(after['scale'] if accepted else np.ones(3)).tolist(),
                check_gain_mm=gain, scale_bounds=list(scale_bounds),
                scale_at_bound=[bool(abs(s-scale_bounds[0])<1e-4 or abs(s-scale_bounds[1])<1e-4) for s in after['scale']],
                point_counts=dict(model=len(model), train=len(train), check=len(check)),
                protocol='Rigid alignment then bounded authored-axis scaling; 90% observed and 80% model distance trimming; fixed 1 mm scale prior; source pixels split before fitting.',
                limitation='Global dimensions only. Partial visibility, pose errors and masks can bias the fit. Check pixels are from the same photographs, not new viewpoints.',
                GT_used=False, input_mesh_replaced=False)
