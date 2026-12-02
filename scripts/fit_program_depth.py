"""Conditional depth refinement of a frozen generated mesh. No GT inputs."""
from _bootstrap import ROOT
import argparse, hashlib, json, time
from pathlib import Path
import numpy as np
import trimesh
from geometry.program_depth_fit import fit_dimensions


def depth_points(measurement):
    report_path = measurement/'report.json'
    report = json.loads(report_path.read_text())
    if report.get('camera_extrinsics_supplied') is not False or not report.get('input_preprocessing_verified'):
        raise ValueError('Require recorded observation-only masks and unknown-extrinsic measurement provenance')
    if report.get('GT_used', report.get('GT_read', False)):
        raise ValueError('Reference geometry must not enter depth fitting')
    arrays = np.load(measurement/'processed_depths.npz')
    train, check = [], []
    accepted = report.get('accepted_view_ids', report.get('fused_view_ids', []))
    if len(accepted) < 2:
        raise ValueError('At least two accepted measured views are required; do not fit dimensions to one partial face')
    for i in accepted:
        depth = arrays[f'arr_{i}']; y, x = np.where(np.isfinite(depth)&(depth > .02)&(depth < 4))
        fx, fy, cx, cy = report['processed_intrinsics'][i]; z = depth[y, x]
        points = np.c_[(x-cx)*z/fx, (y-cy)*z/fy, z]
        pose = np.asarray(report['T_reference_camera'][i], dtype=float)
        points = points@pose[:3, :3].T+pose[:3, 3]
        # Deterministic interleaved pixels, disjoint before voxel selection.
        hold = (x+3*y)%5 == 0
        train.append(points[~hold]); check.append(points[hold])
    return np.concatenate(train), np.concatenate(check), accepted


def fit(mesh_path, measurement, output):
    output.mkdir(parents=True, exist_ok=False); start = time.monotonic()
    mesh = trimesh.load(mesh_path, force='mesh', process=False)
    train, check, views = depth_points(measurement)
    points = trimesh.sample.sample_surface(mesh, 30000, seed=57)[0]
    result = fit_dimensions(points, train, check)
    result['accepted_view_ids']=views
    from geometry.program_depth_residual import make_packet
    residuals=make_packet(mesh,measurement,result,output/'source_residuals')
    result['source_residuals']=residuals
    center = np.asarray(result['center_m']); scale = np.asarray(result['applied_scale'])
    matrix = np.eye(4); matrix[:3, :3] = np.diag(scale); matrix[:3, 3] = center-scale*center
    mesh.apply_transform(matrix); mesh.export(output/'mesh.ply')
    inputs = [mesh_path, measurement/'report.json', measurement/'processed_depths.npz']
    result.update(source_mesh=str(mesh_path), measurement=str(measurement), accepted_view_ids=views,
                  input_sha256={str(p): hashlib.sha256(p.read_bytes()).hexdigest() for p in inputs},
                  implementation_sha256=hashlib.sha256(Path(fit_dimensions.__code__.co_filename).read_bytes()).hexdigest(),
                  native_frame_transform=matrix.tolist(), elapsed_s=time.monotonic()-start,
                  measurement_dependency='Cached observation-only masks and poses; preprocessing cost is not zero and must be counted separately.',
                  scope='Conditional fixed-output depth refinement, not a new end-to-end Agent reconstruction')
    (output/'fit.json').write_text(json.dumps(result, indent=2))
    # Apply the exact affine transform to evaluated geometry through a parent,
    # retaining modifiers, materials, all native objects and names.
    code = ('from mathutils import Matrix\n'
            'roots=[o for o in bpy.context.scene.objects if o.parent is None]\n'
            'p=bpy.data.objects.new("DepthDimensionFit",None)\n'
            'bpy.context.collection.objects.link(p)\n'
            'for o in roots:\n    m=o.matrix_world.copy(); o.parent=p; o.matrix_world=m\n'
            f'p.matrix_world=Matrix({matrix.tolist()!r})\n')
    (output/'apply_depth_fit.py').write_text(code)
    return result


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--mesh',type=Path,required=True); p.add_argument('--measurement',type=Path,required=True)
    p.add_argument('--output',type=Path,required=True); a=p.parse_args()
    r=fit(a.mesh.resolve(),a.measurement.resolve(),a.output.resolve())
    print(json.dumps({k:r[k] for k in ('accepted','applied_scale','check_gain_mm','elapsed_s')}))


if __name__ == '__main__': main()
