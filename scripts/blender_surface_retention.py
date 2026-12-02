"""Measured-reference diagnostics, in Blender, without target geometry or alignment.

This does not decide whether a surface is an object, gripper, or valid part.
An intentional removal can lower retention; the agent must check the photographs.
"""
import hashlib
import numpy as np
from mathutils.bvhtree import BVHTree


def snapshot_surfaces(objects, depsgraph):
    """Copy evaluated world geometry before agent code can mutate references."""
    rows = []
    for obj in objects:
        evaluated = obj.evaluated_get(depsgraph)
        mesh = evaluated.to_mesh()
        try:
            mesh.calc_loop_triangles()
            vertices = np.empty(len(mesh.vertices) * 3, dtype=np.float64)
            mesh.vertices.foreach_get('co', vertices)
            vertices = vertices.reshape(-1, 3)
            transform = np.array(evaluated.matrix_world)
            vertices = vertices @ transform[:3, :3].T + transform[:3, 3]
            faces = np.empty(len(mesh.loop_triangles) * 3, dtype=np.int32)
            mesh.loop_triangles.foreach_get('vertices', faces)
            faces = faces.reshape(-1, 3)
            if len(faces):
                rows.append(dict(name=obj.name, vertices=vertices, faces=faces))
        finally:
            evaluated.to_mesh_clear()
    return rows


def _tree(rows):
    vertices, faces, offset = [], [], 0
    for row in rows:
        vertices.extend(row['vertices'].tolist())
        faces.extend((row['faces'] + offset).tolist())
        offset += len(row['vertices'])
    if not faces:
        raise ValueError('Surface diagnostic requires nonempty reference and output')
    return BVHTree.FromPolygons(vertices, faces, all_triangles=True)


def _distances(rows, tree, samples, seed):
    result = []
    rng = np.random.default_rng(seed)
    for row in rows:
        triangles = row['vertices'][row['faces']]
        areas = np.linalg.norm(np.cross(triangles[:, 1] - triangles[:, 0],
                                       triangles[:, 2] - triangles[:, 0]), axis=1) / 2
        area = float(areas.sum())
        if area <= 0:
            continue
        chosen = triangles[rng.choice(len(triangles), samples, p=areas / area)]
        u = np.sqrt(rng.random(samples))[:, None]
        v = rng.random(samples)[:, None]
        points = (1-u)*chosen[:, 0] + u*(1-v)*chosen[:, 1] + u*v*chosen[:, 2]
        distances = np.array([tree.find_nearest(tuple(point))[3] for point in points])
        result.append(dict(name=row['name'], area_m2=area, samples=samples,
            mean_distance_mm=float(distances.mean()*1000),
            p95_distance_mm=float(np.quantile(distances, .95)*1000),
            fraction_within={f'{mm}mm':float(np.mean(distances <= mm/1000+1e-7))
                             for mm in (1, 2, 5)}))
    total = sum(r['area_m2'] for r in result)
    if not total:
        raise ValueError('Surface diagnostic requires positive surface area')
    aggregate = dict(area_m2=total, samples=sum(r['samples'] for r in result),
        mean_distance_mm=sum(r['mean_distance_mm']*r['area_m2']/total for r in result),
        fraction_within={f'{mm}mm':sum(r['fraction_within'][f'{mm}mm']*r['area_m2']/total
                                     for r in result) for mm in (1, 2, 5)})
    return dict(aggregate=aggregate, groups=result)


def surface_retention(reference, output, samples_per_group=2048, seed=20261120):
    def signature(rows):
        digest = hashlib.sha256()
        for row in rows:
            digest.update(row['name'].encode())
            digest.update(row['vertices'].tobytes()); digest.update(row['faces'].tobytes())
        return digest.hexdigest()
    return dict(version=1, seed=seed, samples_per_group=samples_per_group,
        reference_geometry_sha256=signature(reference), output_geometry_sha256=signature(output),
        reference_to_output=_distances(reference, _tree(output), samples_per_group, seed),
        output_to_reference=_distances(output, _tree(reference), samples_per_group, seed+1),
        alignment='none; same estimated metric frame', GT_read=False,
        scope='Area-weighted sampled surface distances to the PRE-CODE measurement. '
              'Not semantic correctness or true object completeness. Inspect source photos to '
              'distinguish unintended loss from deliberate removal of background/gripper. '
              'Retain uncertain observed surfaces explicitly; do not assign them to a named '
              'part without photo evidence. No automatic candidate rejection or selection.')
