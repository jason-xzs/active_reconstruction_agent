"""Trusted numerical operation outcomes, separate from generator claims."""
import hashlib
import json
from pathlib import Path


def operation_diagnostics(output):
    output=Path(output);mesh=output/'mesh.ply'
    current=hashlib.sha256(mesh.read_bytes()).hexdigest() if mesh.exists() else None
    rows=[]
    for path in sorted((output/'depth_completion_proposals').glob('*/proposal.json'),key=lambda p:p.stat().st_mtime)[-3:]:
        proposal=json.loads(path.read_text());report=proposal.get('completion',{})
        row={k:report.get(k) for k in (
            'candidate_accepted','inferred_surface_fraction','inference_beyond_limit_fraction',
            'max_inference_distance_m','free_space_conflict_before','free_space_conflict_after',
            'recorded_depth_mean_before_m','recorded_depth_mean_after_m',
            'boundary_edges_before','boundary_edges_after','watertight')}
        row.update(operation='measured_surface_completion',source_mesh_sha256=proposal.get('source_mesh_sha256'),
            applies_to_current_mesh=bool(current and current==proposal.get('source_mesh_sha256')),
            staged=proposal.get('ready',False),GT_read=False)
        from geometry.completion_diagnostics import completion_criteria,unsupported_completion_regions
        row['acceptance_diagnostics']=completion_criteria(report)
        evidence=path.parent/'completed/completion_evidence.npz'
        if evidence.exists():
            import numpy as np
            measured=None;points_file=output/'measurement_points.npz'
            if points_file.exists():
                with np.load(points_file,allow_pickle=False) as saved:measured=saved['xyz']
                row['recorded_points_sha256']=hashlib.sha256(points_file.read_bytes()).hexdigest()
            with np.load(evidence,allow_pickle=False) as data:
                row['unsupported_region_diagnostics']=unsupported_completion_regions(
                    data['xyz'],data['distance_to_measured_mesh'],data['free_space_conflict'],report['max_inference_distance_m'],recorded_points=measured)
        rows.append(row)
    return dict(operations=rows,
        scope='Numerical proposal outcomes, not generator self-report or quality approval. Older mesh bindings are historical. A rejected completion can mean unsupported inference or an unsuitable operation: reassess the operator or obtain targeted evidence; repeating that rejected operation is not a repair. Low observed-depth error alone does not validate inferred regions.')
