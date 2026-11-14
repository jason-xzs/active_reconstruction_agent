"""Small RGB-D object-localization front end for the grasp action packet.

It deliberately uses only the rendered image/depth and camera calibration. The
known simulator pose is retained separately for evaluation and never fed to the
grasp candidate selector.
"""
from __future__ import annotations

import numpy as np
from scipy.ndimage import binary_opening, label


def _quat_to_matrix(q: np.ndarray) -> np.ndarray:
    w, x, y, z = q
    return np.array([
        [1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)],
        [2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)],
        [2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)],
    ], dtype=np.float64)


def estimate_object_center(rgb: np.ndarray, depth: np.ndarray, camera_pos: np.ndarray,
                           camera_quat: np.ndarray, intrinsics: np.ndarray,
                           object_name: str) -> tuple[np.ndarray | None, float, int]:
    """Return a world-frame center estimate, confidence and pixel count."""
    rgb = np.asarray(rgb)[..., :3].astype(np.float32) / 255.0
    r, g, b = rgb[..., 0], rgb[..., 1], rgb[..., 2]
    chroma = np.max(rgb, axis=-1) - np.min(rgb, axis=-1)
    if object_name == "cube":
        # The generated cube has saturated red/green/blue/yellow/purple/cyan faces.
        color = (chroma > 0.22) & (np.max(rgb, axis=-1) > 0.30)
    else:
        # Generated doll: pink torso, peach head and dark shoes.
        color = ((r > g * 1.18) & (r > b * 1.05) & (r > 0.28)) | ((b > r * 1.25) & (b > g * 1.15))
    valid = np.isfinite(depth) & (depth > 0.05) & (depth < 3.5)
    if object_name != 'cube':
        # The pale head is not reliably saturated and occludes the pink torso
        # from above. Use calibrated depth foreground in the known tabletop
        # work area; no simulator object pose or object mesh is consulted.
        k = np.asarray(intrinsics)
        fx, fy, cx, cy = (k[0, 0], k[1, 1], k[0, 2], k[1, 2]) if k.shape == (3, 3) else k.reshape(-1)[:4]
        yy, xx = np.indices(depth.shape)
        z = np.where(valid, depth, 0.0)
        all_camera_points = np.stack(((xx - cx) * z / fx, (yy - cy) * z / fy, z), axis=-1)
        all_world = all_camera_points @ _quat_to_matrix(np.asarray(camera_quat)).T + np.asarray(camera_pos)
        color = ((np.abs(all_world[..., 0]) < 0.23) & (np.abs(all_world[..., 1]) < 0.23)
                 & (all_world[..., 2] > 0.77) & (all_world[..., 2] < 1.08))
    mask = binary_opening(color & valid, structure=np.ones((3, 3), dtype=bool))
    labels, n = label(mask)
    if n == 0:
        return None, 0.0, 0
    if object_name == "cube":
        # Six face colours are intentionally disconnected at cube edges.  A
        # largest-component rule would keep only one face and bias the grasp
        # point; all saturated components are object pixels in this controlled
        # asset (the table/Franka are low-chroma).
        component = mask
    else:
        sizes = np.bincount(labels.ravel())
        sizes[0] = 0
        component = labels == int(np.argmax(sizes))
    count = int(component.sum())
    if count < 12:
        return None, float(count / 1000.0), count
    yy, xx = np.nonzero(component)
    z = depth[component].astype(np.float64)
    k = np.asarray(intrinsics)
    if k.shape == (3, 3):
        fx, fy, cx, cy = float(k[0, 0]), float(k[1, 1]), float(k[0, 2]), float(k[1, 2])
    else:
        fx, fy, cx, cy = [float(v) for v in k.reshape(-1)[:4]]
    pc = np.stack(((xx - cx) * z / fx, (yy - cy) * z / fy, z), axis=-1)
    world = pc @ _quat_to_matrix(np.asarray(camera_quat, dtype=np.float64)).T + np.asarray(camera_pos)
    center = np.median(world, axis=0)
    if object_name == "cube":
        # A top RGB-D view often sees one saturated face rather than a
        # symmetric set of surface samples.  The median of that face is
        # biased toward its visible edge; the XY midpoint of its calibrated
        # 3-D extent is a better grasp-center estimate and remains RGB-D
        # observation-derived (it does not read the simulator root pose).
        center[:2] = 0.5 * (np.min(world[:, :2], axis=0) + np.max(world[:, :2], axis=0))
    confidence = float(min(1.0, count / 500.0))
    return center, confidence, count
