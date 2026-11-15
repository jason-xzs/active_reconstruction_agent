"""Export an inspectable asset even when code review or acquisition fails.

Only registered acquired RGB-D is fused. Never fill unseen surfaces or rewrite
the episode's failure. Output availability and full-object quality are separate.
"""
from _bootstrap import ROOT
import argparse
import hashlib
import json
from pathlib import Path
import time

import numpy as np
import trimesh

from reconstruction import load_observations
from benchmark_frozen_reconstruction import tsdf, valid_depth_records


def validate_mesh(mesh):
    if not isinstance(mesh, trimesh.Trimesh) or len(mesh.faces) < 32 or len(mesh.vertices) < 16:
        raise ValueError('Insufficient triangle surface for an inspectable asset')
    if not np.isfinite(mesh.vertices).all() or mesh.faces.min() < 0 or mesh.faces.max() >= len(mesh.vertices):
        raise ValueError('Invalid geometry coordinates or connectivity')
    if not np.isfinite(mesh.area) or mesh.area <= 1e-8 or max(mesh.extents) > 2:
        raise ValueError('Invalid surface area or metric workspace extent')
    return dict(vertices=len(mesh.vertices), triangles=len(mesh.faces), area_m2=float(mesh.area),
        extents_m=mesh.extents.tolist(), watertight=bool(mesh.is_watertight),
        scope='File/surface validity only; not completeness, accuracy, or part identity')


def deliver(run, output, voxel=.00075):
    run, output = Path(run).resolve(), Path(output).resolve()
    metadata_path = run / 'metadata.json'
    original_metadata = metadata_path.read_bytes()
    meta = json.loads(original_metadata)
    if meta.get('episode_status') not in ('completed', 'failed', 'interrupted'):
        raise ValueError('Delivery requires an ended episode')
    output.mkdir(parents=True, exist_ok=False)
    started = time.monotonic()
    result = dict(source=str(run), source_episode_status=meta['episode_status'],
        source_failure_reason=meta.get('failure_reason'), asset_available=False,
        full_asset_accepted=False, semantic_parts_verified=False,
        API_calls=0, GT_read=False, fallback_used=False, errors=[])
    code_mesh = run / 'mesh.ply'
    if code_mesh.is_file():
        try:
            result['code_asset'] = dict(path=str(code_mesh),
                sha256=hashlib.sha256(code_mesh.read_bytes()).hexdigest(),
                **validate_mesh(trimesh.load(code_mesh, force='mesh', process=False)))
        except (ValueError, OSError) as error:
            result['errors'].append(dict(stage='code_asset_validation', reason=str(error)))
    records_path = run / 'observations.jsonl'
    try:
        records = load_observations(records_path)
        valid = valid_depth_records({'color_observations': records})
        result['registered_RGBD_records'] = len(valid)
        if not valid:
            raise ValueError('No registered RGB-D evidence; an asset cannot be fabricated')
        mesh, fusion = tsdf({'color_observations': valid}, output, 'open3d_tsdf', voxel)
        check = validate_mesh(mesh)
        mesh.export(output / 'mesh.ply')
        mesh.export(output / 'mesh.glb')
        # Verify the actual portable delivery, not merely the in-memory mesh.
        validate_mesh(trimesh.load(output / 'mesh.glb', force='mesh', process=False))
        (output / 'fusion.json').write_text(json.dumps(fusion, indent=2))
        result.update(asset_available=True, measured_surface=check,
            representation='registered_measured_surface',
            measured_asset=str(output / 'mesh.glb'),
            artifact_sha256={name: hashlib.sha256((output / name).read_bytes()).hexdigest()
                for name in ('mesh.ply', 'mesh.glb')},
            observations_sha256=hashlib.sha256(records_path.read_bytes()).hexdigest(),
            completion_status='partial_or_unverified', unknown_space_filled=False)
    except (ValueError, OSError, RuntimeError) as error:
        result['errors'].append(dict(stage='measured_delivery', reason=str(error)))
    reviewed = meta.get('reconstruction_feedback') or {}
    code_reviewed = bool(result.get('code_asset') and reviewed.get('visible_geometry_acceptable') is True)
    if code_reviewed or not result['asset_available'] and result.get('code_asset'):
        result.update(asset_available=True, selected_asset=str(code_mesh),
            selected_basis='existing_code_asset', code_reviewed_visible_geometry=code_reviewed)
    elif result['asset_available']:
        result.update(selected_asset=result['measured_asset'], selected_basis='measured_surface',
            fallback_used=True, fallback_reason='Code asset absent or visible geometry not reviewed as acceptable')
    result['elapsed_seconds'] = time.monotonic() - started
    result['scope'] = ('Deliver an inspectable recorded surface without promoting failed motion, '
        'unseen completion, or semantic part reconstruction to success. Raw observations and code candidates remain unchanged.')
    assert metadata_path.read_bytes() == original_metadata
    (output / 'delivery.json').write_text(json.dumps(result, indent=2))
    (output / 'metadata.json').write_text(json.dumps(dict(
        method='Open3D_TSDF_observed_delivery',episode_status='completed' if result.get('measured_asset') else 'failed',
        source=str(run),source_episode_status=meta['episode_status'],sensor_mode='rgbd',
        API_calls=0,GT_used_for_generation=False,full_asset_accepted=False,
        semantic_parts_verified=False,completion_status='partial_or_unverified'),indent=2))
    return result


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--run', type=Path, required=True)
    p.add_argument('--output', type=Path)
    p.add_argument('--voxel-m', type=float, default=.00075)
    args = p.parse_args()
    if not 0 < args.voxel_m <= .005:
        p.error('Voxel size must be positive and at most 5 mm')
    report = deliver(args.run, args.output or args.run / 'delivery', args.voxel_m)
    print(json.dumps({k: v for k, v in report.items() if k not in ('code_asset', 'measured_surface')}, indent=2))
    return 0 if report['asset_available'] else 2


if __name__ == '__main__':
    raise SystemExit(main())
