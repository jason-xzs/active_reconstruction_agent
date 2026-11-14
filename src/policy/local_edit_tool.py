"""Stage an explicitly requested C2 local-depth hypothesis, bound to a scene."""
import hashlib
import json
from pathlib import Path
import numpy as np


def plan_local_depth_edit(output, calibration, contract, object_name, center_object_m,
                          radius_m, directions_object, reason):
    import trimesh
    from PIL import Image
    from geometry.local_surface import load_editable_object
    from geometry.local_edit_evidence import displacement_field, fit_local_displacement
    from sensing.measured_depth import surface_packet, measurement_pose_allowed
    from sensing.vision_geometry import transform
    if contract.get('stage') != 'geometry':
        raise ValueError('A local depth edit requires a reviewed geometry defect')
    if not isinstance(reason, str) or not reason.strip():
        raise ValueError('Name the photographic defect and why this operation could explain it')
    out = Path(output)
    vertices, faces, row = load_editable_object(out, object_name)
    matrix = np.asarray(row['matrix_world'])
    world = vertices@matrix[:3, :3].T+matrix[:3, 3]
    mesh = trimesh.Trimesh(world, faces, process=False)
    # Lock the entire proposal when it reaches a measured/group open boundary:
    # this operator deforms interiors; it cannot authorize filling missing faces.
    edge, count = np.unique(np.sort(mesh.edges, axis=1), axis=0, return_counts=True)
    boundary = np.unique(edge[count == 1])
    vertex_field = displacement_field(world, center_object_m, radius_m, directions_object)
    if len(boundary) and np.max(np.abs(vertex_field[boundary])) > 1e-8:
        raise ValueError('Patch reaches an open boundary; use a smaller interior or a topology-specific operation')
    points, face_id = trimesh.sample.sample_surface(mesh, 6000, seed=8421)
    normals = mesh.face_normals[face_id]
    field = displacement_field(points, center_object_m, radius_m, directions_object)
    records = calibration.get('measured_completion_observations', [])
    measured, measured_normals, keys = [], [], []
    for record in records:
        if not measurement_pose_allowed(record) or record.get('registration_valid') is False:
            continue
        if record.get('sensor_mode') != 'rgbd' or not record.get('depth_npy'):
            continue
        key = [record['step'], record['camera']]
        if key in keys:
            continue
        static = record.get('object_pose_source') == 'calibrated_static_workspace_frame' and not record.get('robot_grippers')
        p, n, _ = surface_packet([record], [np.asarray(Image.open(record['rgb']).convert('RGB'))],
            [np.load(record['mask_npy'], allow_pickle=False)], [np.load(record['depth_npy'], allow_pickle=False)],
            table_height_m=None if static else .75)
        pose = transform(record['object_pos_xyz'], record['object_quat_wxyz'])
        p, n = (p-pose[:3, 3])@pose[:3, :3], n@pose[:3, :3]
        keep = np.linalg.norm(p-np.asarray(center_object_m), axis=1) < radius_m+.006
        measured.append(p[keep]); measured_normals.append(n[keep]); keys.append(key)
    if not keys:
        raise ValueError('No registered RGB-D records are available')
    report, j, s = fit_local_displacement(points, normals, np.concatenate(measured),
        np.concatenate(measured_normals), field)
    binding = dict(object_name=object_name, center_object_m=center_object_m, radius_m=radius_m,
        directions_object=directions_object, source_scene_sha256=row['scene_sha256'],
        source_mesh_sha256=row['export_sha256'], record_keys=keys, hypothesis_reason=reason)
    token = hashlib.sha256(json.dumps(binding, sort_keys=True).encode()).hexdigest()[:20]
    folder = out/'local_depth_edits'; folder.mkdir(exist_ok=True)
    path = folder/(token+'.npz')
    proposed = world+np.einsum('ncd,d->nc', vertex_field, report['parameter_delta_m'])
    inverse = np.linalg.inv(matrix)
    local = proposed@inverse[:3, :3].T+inverse[:3, 3]
    local[(vertex_field == 0).all(axis=(1, 2))] = vertices[(vertex_field == 0).all(axis=(1, 2))]
    np.savez_compressed(path, source_vertices=vertices, vertices=local, faces=faces,
        matrix_world=matrix, points=points, normals=normals, field=field, current_jacobian=j, surface_jacobian=s)
    ready = report['action'] == 'edit_then_verify'
    plan = dict(**binding, **report, plan_id=token, path=str(path.resolve()),
        sha256=hashlib.sha256(path.read_bytes()).hexdigest(), ready=ready,
        code=f'apply_local_depth_edit({token!r})' if ready else None,
        scope='Agent-declared compact displacement and conditional measured fit. Not topology repair, automatic part discovery, calibrated posterior, or final acceptance. '
              'Acquire means evidence is insufficient for this operation; revise_operation means inspect correspondence or choose another operation. '
              'Retain_then_verify means no consequential displacement is supported; inspect other domains without promoting the asset. '
              'Only edit_then_verify can be executed, and existing numerical/visual guards still apply.')
    (folder/(token+'.json')).write_text(json.dumps(plan, indent=2))
    calibration.setdefault('local_depth_edits', {})[token] = plan
    (out/'inputs/cameras.json').write_text(json.dumps(calibration, indent=2))
    return {'text': [json.dumps(plan)]}
