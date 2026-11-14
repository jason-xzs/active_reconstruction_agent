"""Area-aware UV sampling for coarse procedural meshes, inside Blender only."""
import bpy
import numpy as np


def surface_atlas(meshes, faces, size=2048):
    if len(faces) > 100000:
        raise ValueError('Surface-UV diagnostic is limited to coarse code meshes')
    polygon_indices = [poly.index for obj, poly, vertices, color in faces]
    bpy.ops.object.select_all(action='DESELECT')
    for obj in meshes:
        obj.select_set(True)
    bpy.context.view_layer.objects.active = meshes[0]
    bpy.ops.object.mode_set(mode='EDIT')
    try:
        bpy.ops.mesh.select_all(action='SELECT')
        bpy.ops.uv.smart_project(angle_limit=1.1519173, island_margin=.012,
            area_weight=0., correct_aspect=True, scale_to_bounds=True)
    finally:
        bpy.ops.object.mode_set(mode='OBJECT')
    atlas = np.ones((size, size, 4), dtype=np.float32)
    positions, normals, pixels = [], [], []
    covered = np.zeros((size, size), bool)
    for (obj, _, vertices, color), polygon_index in zip(faces, polygon_indices):
        poly = obj.data.polygons[polygon_index]
        uv = np.array([obj.data.uv_layers.active.data[i].uv for i in poly.loop_indices]) * size
        edge1, edge2 = uv[1] - uv[0], uv[2] - uv[0]
        determinant = edge1[0] * edge2[1] - edge1[1] * edge2[0]
        if abs(determinant) < 1e-9:
            continue
        lo = np.floor(uv.min(0)).astype(int).clip(0, size - 1)
        hi = np.ceil(uv.max(0)).astype(int).clip(0, size - 1)
        yy, xx = np.mgrid[lo[1]:hi[1]+1, lo[0]:hi[0]+1]
        qx, qy = xx + .5 - uv[0, 0], yy + .5 - uv[0, 1]
        u = (qx * edge2[1] - qy * edge2[0]) / determinant
        v = (edge1[0] * qy - edge1[1] * qx) / determinant
        inside = (u >= -1e-8) & (v >= -1e-8) & (u + v <= 1 + 1e-8)
        x, y = xx[inside], yy[inside]
        if not len(x):
            continue
        u, v = u[inside], v[inside]
        positions.append(vertices[0] * (1-u-v)[:, None] + vertices[1] * u[:, None] + vertices[2] * v[:, None])
        normal = np.cross(vertices[1] - vertices[0], vertices[2] - vertices[0])
        normal /= max(np.linalg.norm(normal), 1e-12)
        normals.append(np.repeat(normal[None, :], len(x), axis=0))
        pixels.append(np.column_stack((y, x)))
        atlas[y, x, :3] = color
        covered[y, x] = True
    if not positions:
        raise ValueError('UV unwrap produced no surface samples')
    pixels = np.concatenate(pixels)
    return atlas, np.concatenate(positions), np.concatenate(normals), pixels[:, 0], pixels[:, 1], covered


def dilate_uv_gutters(atlas, covered, width=4):
    """Extend island boundary colors without overwriting any surface texel."""
    filled = covered.copy()
    for _ in range(width):
        colors = np.zeros_like(atlas[..., :3])
        counts = np.zeros(filled.shape, np.uint8)
        for dy, dx in ((-1, 0), (1, 0), (0, -1), (0, 1)):
            valid = np.roll(filled, (dy, dx), axis=(0, 1))
            if dy == -1:valid[-1] = False
            if dy == 1:valid[0] = False
            if dx == -1:valid[:, -1] = False
            if dx == 1:valid[:, 0] = False
            colors += np.roll(atlas[..., :3], (dy, dx), axis=(0, 1)) * valid[..., None]
            counts += valid
        new = ~filled & (counts > 0)
        atlas[new, :3] = colors[new] / counts[new, None]
        filled |= new
