"""Recover authored metric geometry without using a reference mesh or GT scale."""
from __future__ import annotations

import hashlib
import json
from pathlib import Path
import subprocess

import numpy as np
import trimesh


def export_metric_mesh(output: Path, compiler: Path, source_name='final.scad') -> dict:
    """Compile the SCAD again: upstream OBJ and even exported STL are normalized.

    The generation brief specifies millimetres. Conversion preserves whatever
    size and position the model actually authored, including any inference error.
    Upstream material-bearing assets remain untouched in their native units.
    """
    output = output.resolve()
    if source_name not in ('final.scad','draft.scad'):raise ValueError('Expected an official final or partial draft')
    source = output / source_name
    build = output / 'metric_build'
    build.mkdir(exist_ok=True)
    raw = build / 'authored_mm.stl'
    # A failed recompile must never publish an earlier mesh as its result.
    raw.unlink(missing_ok=True)
    command = [str(compiler.resolve()), str(source), '-o', str(raw),
               '--export-format', 'binstl', '--backend', 'Manifold', '--enable', 'all']
    with (build / 'compile.log').open('w') as log:
        completed = subprocess.run(command, cwd=output, stdout=log, stderr=log, timeout=600)
    if completed.returncode or not raw.exists():
        raise RuntimeError('Metric SCAD compilation failed; see metric_build/compile.log')
    mesh = trimesh.load(raw, force='mesh', process=False)
    if not len(mesh.faces) or not np.isfinite(mesh.vertices).all():
        raise ValueError('Metric SCAD compilation produced empty or nonfinite geometry')
    bounds_mm = mesh.bounds.copy()
    mesh.apply_scale(.001)
    mesh.export(output / 'mesh.ply')
    report = {
        'source': source_name,
        'partial_draft': source_name == 'draft.scad',
        'source_sha256': hashlib.sha256(source.read_bytes()).hexdigest(),
        'compiler_command': command,
        'authored_units': 'millimetres as requested in the generation brief',
        'metric_mesh': 'mesh.ply', 'metric_units': 'metres',
        'bounds_authored_mm': bounds_mm.tolist(), 'bounds_metric_m': mesh.bounds.tolist(),
        'scale_applied': .001, 'translation_applied': [0, 0, 0],
        'gt_alignment_or_scale_fit': False,
        'upstream_assets': 'final.obj and final_painted.obj retain upstream unit-bbox coordinates; do not evaluate them as metric meshes',
    }
    (output / 'metric_conversion.json').write_text(json.dumps(report, indent=2))
    return report
