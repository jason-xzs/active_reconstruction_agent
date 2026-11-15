"""Observation loading and offline mesh metrics, plus legacy RGB-D baselines.

The default RGB agent uses online_reconstruction -> viga_adapter, not the TSDF
or depth-cloud functions retained here. GT is read only by explicit offline
metric calls; none of these metric results feed robot control or model selection.
"""
from __future__ import annotations

import json
from pathlib import Path
from typing import Iterable

import numpy as np
from skimage.measure import marching_cubes
import trimesh


def load_observations(path: str | Path, *, include_manipulation_only=False) -> list[dict]:
    from runtime.result_paths import resolve_artifact, resolve_record_paths
    path = resolve_artifact(path)
    records = [json.loads(line) for line in path.read_text().splitlines() if line.strip()]
    if not include_manipulation_only:
        from runtime.observation_roles import reconstruction_records
        records = reconstruction_records(records)
    return [resolve_record_paths(record,path.parent) for record in records]


def quat_to_matrix_wxyz(q: Iterable[float]) -> np.ndarray:
    w, x, y, z = np.asarray(q, dtype=np.float64)
    return np.array([
        [1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)],
        [2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)],
        [2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)],
    ])


def integrate_tsdf(records: list[dict], volume_min=(-0.18, -0.18, -0.22), volume_max=(0.18, 0.18, 0.22), voxel=0.004, trunc=0.025):
    """Fuse depth images using projective TSDF integration.

    Records contain camera RGB/depth paths, camera pose wxyz/xyz and intrinsics.
    This is intentionally a small CPU reference implementation for a single object.
    """
    volume_min = np.asarray(volume_min, dtype=np.float64)
    volume_max = np.asarray(volume_max, dtype=np.float64)
    dims = np.ceil((volume_max - volume_min) / voxel).astype(int) + 1
    xs = volume_min[0] + np.arange(dims[0]) * voxel
    ys = volume_min[1] + np.arange(dims[1]) * voxel
    zs = volume_min[2] + np.arange(dims[2]) * voxel
    # z-major flatten keeps memory manageable at ~5M voxels for default bounds.
    grid = np.stack(np.meshgrid(xs, ys, zs, indexing="ij"), axis=-1).reshape(-1, 3)
    tsdf = np.ones(grid.shape[0], dtype=np.float32)
    weight = np.zeros(grid.shape[0], dtype=np.float32)
    for rec in records:
        depth = np.load(rec["depth_npy"]).astype(np.float32)
        mask_path = rec.get("mask_npy")
        if mask_path:
            mask = np.load(mask_path).astype(bool)
        else:
            mask = np.isfinite(depth)
        h, w = depth.shape[:2]
        k = rec["intrinsics"]
        fx, fy, cx, cy = k[0], k[1], k[2], k[3]
        r_wc = quat_to_matrix_wxyz(rec["camera_quat_wxyz"])
        t_wc = np.asarray(rec["camera_pos_xyz"], dtype=np.float64)
        # Grid coordinates are canonical object coordinates. Transform them into
        # world coordinates using the recorded object pose before projection.
        r_wo = quat_to_matrix_wxyz(rec["object_quat_wxyz"])
        t_wo = np.asarray(rec["object_pos_xyz"], dtype=np.float64)
        grid_world = grid @ r_wo.T + t_wo
        p_c = (grid_world - t_wc) @ r_wc  # world to camera for row-vector convention
        z = p_c[:, 2]
        u = np.rint(fx * p_c[:, 0] / np.maximum(z, 1e-8) + cx).astype(int)
        v = np.rint(fy * p_c[:, 1] / np.maximum(z, 1e-8) + cy).astype(int)
        valid = (z > 0.03) & (u >= 0) & (u < w) & (v >= 0) & (v < h)
        valid_idx = np.flatnonzero(valid)
        if not len(valid_idx):
            continue
        d = depth[v[valid_idx], u[valid_idx]]
        m = mask[v[valid_idx], u[valid_idx]] & np.isfinite(d) & (d > 0.03)
        valid_idx = valid_idx[m]
        if not len(valid_idx):
            continue
        sdf = d[m] - z[valid_idx]
        in_band = sdf > -trunc
        idx = valid_idx[in_band]
        vals = np.clip(sdf[in_band] / trunc, -1.0, 1.0)
        tsdf[idx] = (tsdf[idx] * weight[idx] + vals) / (weight[idx] + 1.0)
        weight[idx] += 1.0
    field = tsdf.reshape(tuple(dims))
    # Unobserved voxels stay outside. Marching cubes needs a sign change; fill a
    # conservative observed shell by nearest valid TSDF values.
    observed = weight.reshape(tuple(dims)) > 0
    if observed.any():
        # Set unknown cells to +1; this preserves the observed surface sign.
        field[~observed] = 1.0
    verts, faces, normals, values = marching_cubes(field, level=0.0, spacing=(voxel, voxel, voxel))
    verts += volume_min
    return trimesh.Trimesh(vertices=verts, faces=faces, vertex_normals=normals, process=False)


def collect_object_points(records: list[dict], half_extent: tuple[float, float, float] | None = None) -> np.ndarray:
    """Unproject masked RGB-D observations into the canonical object frame."""
    points = []
    for rec in records:
        depth = np.load(rec["depth_npy"]).astype(np.float64)
        mask = np.load(rec["mask_npy"]).astype(bool)
        h, w = depth.shape[:2]
        fx, fy, cx, cy = rec["intrinsics"]
        yy, xx = np.indices((h, w), dtype=np.float64)
        z = depth
        z_safe = np.where(np.isfinite(z), z, 0.0)
        p_c = np.stack(((xx - cx) * z_safe / fx, (yy - cy) * z_safe / fy, z_safe), axis=-1)
        r_cw = quat_to_matrix_wxyz(rec["camera_quat_wxyz"])
        t_cw = np.asarray(rec["camera_pos_xyz"], dtype=np.float64)
        p_w = p_c @ r_cw.T + t_cw
        r_wo = quat_to_matrix_wxyz(rec["object_quat_wxyz"])
        t_wo = np.asarray(rec["object_pos_xyz"], dtype=np.float64)
        p_o = (p_w - t_wo) @ r_wo
        valid = mask & np.isfinite(z) & (z > 0.03)
        p_o = p_o[valid]
        if half_extent is not None and len(p_o):
            extent = np.asarray(half_extent, dtype=np.float64)
            p_o = p_o[np.all(np.abs(p_o) <= extent[None, :], axis=1)]
        if len(p_o):
            points.append(p_o)
    return np.concatenate(points, axis=0) if points else np.empty((0, 3), dtype=np.float64)


def convex_hull_reconstruction(records: list[dict], half_extent: tuple[float, float, float] | None = None) -> trimesh.Trimesh:
    """Build a watertight observed-surface hull for primitive smoke-test assets.

    This is a deterministic reference baseline, not a learned shape prior. The
    bound is only the object crop/segmentation gate; replace it with a detector
    mask for the RGB-only agent experiment.
    """
    points = collect_object_points(records, half_extent=half_extent)
    if len(points) < 16:
        raise ValueError("Too few masked depth points for reconstruction")
    mesh = trimesh.points.PointCloud(points).convex_hull
    mesh.remove_unreferenced_vertices()
    return mesh


def fuse_multicamera_tsdf(records: list[dict], frame_stride: int = 4, voxel: float = 0.003) -> trimesh.Trimesh:
    """Subsample capture times, preserving every camera at each selected time.

    Striding the interleaved record list can silently discard the wrist stream.
    The volume bounds come from observed depth points, not a template mesh.
    """
    selected = [record for record in records if int(record["step"]) % frame_stride == 0]
    points = collect_object_points(selected)
    if len(points) < 16:
        raise ValueError("Too few observed points for TSDF")
    low, high = points.min(axis=0) - 3 * voxel, points.max(axis=0) + 3 * voxel
    return integrate_tsdf(selected, volume_min=low, volume_max=high, voxel=voxel, trunc=4 * voxel)


def sample_surface(mesh: trimesh.Trimesh, n: int = 10000, seed: int = 0) -> np.ndarray:
    rng = np.random.default_rng(seed)
    # trimesh.sample_surface is deterministic enough when seeded via global RNG;
    # use vertex samples as a fallback for degenerate meshes.
    if len(mesh.faces):
        pts, _ = trimesh.sample.sample_surface(mesh, n, seed=rng)
        return np.asarray(pts)
    idx = rng.integers(0, len(mesh.vertices), size=n)
    return np.asarray(mesh.vertices[idx])


def chamfer_and_fscore(pred: trimesh.Trimesh, gt: trimesh.Trimesh, thresholds_mm=(2, 5, 10), n=10000) -> dict:
    from scipy.spatial import cKDTree
    a,fa = trimesh.sample.sample_surface(pred,n,seed=np.random.default_rng(0))
    b,fb = trimesh.sample.sample_surface(gt,n,seed=np.random.default_rng(0))
    da,ia = cKDTree(b).query(a, workers=-1)
    db,ib = cKDTree(a).query(b, workers=-1)
    result = {"chamfer_mean_m": float((da.mean() + db.mean()) / 2), "pred_to_gt_mean_m": float(da.mean()), "gt_to_pred_mean_m": float(db.mean())}
    result['sample_count_per_mesh'] = n
    for name, distances in [('pred_to_gt', da), ('gt_to_pred', db), ('symmetric', np.r_[da, db])]:
        result[name + '_distance_mm'] = {
            'mean': float(distances.mean()*1000),
            'rmse': float(np.sqrt(np.mean(distances**2))*1000),
            'median': float(np.median(distances)*1000),
            **{f'p{p}':float(np.percentile(distances,p)*1000) for p in (90,95,99)},
            'sampled_max': float(distances.max()*1000)}
    # A finite-sample Hausdorff diagnostic, not a certified continuous maximum.
    result['sampled_hausdorff_mm'] = float(max(da.max(),db.max())*1000)
    na,nb=pred.face_normals[fa],gt.face_normals[fb]
    result['normal_consistency_unoriented']=float((np.abs((na*nb[ia]).sum(axis=1)).mean()+np.abs((nb*na[ib]).sum(axis=1)).mean())/2)
    # A reproducible back-facing subset, not a semantic annotation of every
    # body part. Teddy's initial exposed face is canonical +Z.
    back=nb[:,2]<-.5
    result['gt_negative_z_surface']={'definition':'GT surface samples with outward normal Z < -0.5 in canonical coordinates; offline only',
        'samples':int(back.sum()),'mean_distance_mm':float(db[back].mean()*1000) if back.any() else None,
        'recall_at_2mm':float((db[back]<=.002).mean()) if back.any() else None,
        'recall_at_5mm':float((db[back]<=.005).mean()) if back.any() else None}
    for threshold_mm in thresholds_mm:
        t = threshold_mm / 1000.0
        precision = float((da <= t).mean())
        recall = float((db <= t).mean())
        result[f"fscore_at_{threshold_mm}mm"] = float(2 * precision * recall / max(precision + recall, 1e-12))
        result[f"precision_at_{threshold_mm}mm"] = precision
        result[f"recall_at_{threshold_mm}mm"] = recall
    return result


def save_report(mesh: trimesh.Trimesh, out_path: str | Path, gt_path: str | Path | None = None, metrics_name: str = "metrics.json", *, export_mesh: bool = True) -> dict:
    out_path = Path(out_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    if export_mesh:mesh.export(out_path)
    elif not out_path.is_file():raise ValueError('Read-only evaluation requires an existing mesh')
    report = {"mesh": out_path.name, "vertices": int(len(mesh.vertices)), "faces": int(len(mesh.faces))}
    if gt_path:
        gt = trimesh.load_mesh(gt_path, process=False)
        report.update(chamfer_and_fscore(mesh, gt))
    out_path.with_name(metrics_name).write_text(json.dumps(report, indent=2))
    return report
