"""Freeze ended robot observations, run local shared-input baselines, then score.

No model calls, robot replay, or reference geometry in generation. This compares
measured backends on acquired evidence, not acquisition policies or full assets.
"""
from _bootstrap import ROOT
import argparse
import hashlib
import json
from pathlib import Path
import time


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--run', type=Path, required=True)
    p.add_argument('--output', type=Path, required=True)
    p.add_argument('--codex-asset', type=Path, help='Explicit post-capture asset; original episode status remains unchanged')
    a = p.parse_args()
    source = a.run.resolve()
    if not (source / 'robot_exit.json').exists():
        p.error('Wait for the robot process to end before freezing its input')
    from reconstruction import load_observations, save_report
    from benchmark_frozen_reconstruction import tsdf
    import trimesh
    out = a.output.resolve()
    out.mkdir(parents=True, exist_ok=False)
    executed=['scripts/evaluate_codex_pilot.py','scripts/benchmark_frozen_reconstruction.py',
              'src/geometry/measurement_geometry.py','src/sensing/measured_depth.py',
              'src/sensing/measurement_validity.py','src/geometry/robot_visibility.py','src/reconstruction.py']
    (out/'execution_source.json').write_text(json.dumps({name:hashlib.sha256((ROOT/name).read_bytes()).hexdigest()
                                                       for name in executed},indent=2))
    records = load_observations(source / 'observations.jsonl')
    if not records or any(r['camera'] not in ('top', 'wrist_right') for r in records):
        raise ValueError('Missing or forbidden reconstruction observations')
    calibration = {'color_observations': records}
    (out / 'frozen_input.json').write_text(json.dumps(calibration, indent=2))
    rows = []
    for method in ('open3d_tsdf', 'project_tsdf'):
        folder = out / method
        folder.mkdir()
        started = time.monotonic()
        row = {'method': method, 'API_calls': 0, 'GT_geometry_used_for_generation': False}
        try:
            mesh, report = tsdf(calibration, folder, method, .001)
            mesh.export(folder / 'mesh.ply')
            (folder / 'protocol.json').write_text(json.dumps(report, indent=2))
            row.update(status='completed', geometry_seconds=time.monotonic() - started,
                       input_records=len(report.get('input_records', [])),
                       mesh_sha256=hashlib.sha256((folder / 'mesh.ply').read_bytes()).hexdigest())
        except Exception as exc:
            row.update(status='failed', error_type=type(exc).__name__, error=str(exc)[:500])
        rows.append(row)
    # Evaluation is a separate stage, after every generation process ended.
    for row in rows:
        if row['status'] == 'completed':
            folder = out / row['method']
            row['metrics'] = save_report(trimesh.load(folder / 'mesh.ply', force='mesh', process=False),
                                        folder / 'mesh.ply', source / 'gt_mesh.ply', export_mesh=False)
    codex_asset = a.codex_asset.resolve() if a.codex_asset else source
    if (codex_asset / 'mesh.ply').exists() and (a.codex_asset is not None or
            list((source/'harness_assets').glob('*/harness_asset.json'))):
        row = {'method': 'codex_final', 'status': 'completed',
               'source_asset': str(codex_asset),
               'source_mesh_sha256': hashlib.sha256((codex_asset / 'mesh.ply').read_bytes()).hexdigest(),
               'input_warning': 'Check version fusion manifests: Codex can finish before consuming all acquired views.'}
        folder = out / 'codex_final'
        folder.mkdir()
        mesh = trimesh.load(codex_asset / 'mesh.ply', force='mesh', process=False)
        row['metrics'] = save_report(mesh, folder / 'mesh.ply', source / 'gt_mesh.ply')
        baseline = out / 'open3d_tsdf/mesh.ply'
        if baseline.exists():
            from scipy.spatial import cKDTree
            common = trimesh.load(baseline, force='mesh', process=False)
            maximum = max(cKDTree(common.vertices).query(mesh.vertices)[0].max(),
                          cKDTree(mesh.vertices).query(common.vertices)[0].max())
            row['vertex_set_distance_to_open3d_m'] = float(maximum)
            row['same_vertex_geometry_to_1um'] = bool(maximum < 1e-6)
        rows.append(row)
    meta = json.loads((source / 'metadata.json').read_text())
    report = {'source': str(source), 'robot_status': meta['episode_status'],
              'source_observations_sha256': hashlib.sha256((source / 'observations.jsonl').read_bytes()).hexdigest(),
              'records': len(records), 'methods': rows, 'API_calls': 0,
              'scope': 'Same final RGB-D input local backend diagnostic; not an Agent architecture or active acquisition comparison.',
              'independent_full_asset_acceptance_assessed': False}
    (out / 'summary.json').write_text(json.dumps(report, indent=2))
    print(json.dumps(report))


if __name__ == '__main__':
    main()
