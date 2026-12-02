"""Distinguish sensor reconstruction exports from authored or partitioned variants."""
from pathlib import Path


def measurement_candidates(workspace):
    markers=('construction.json','partition.json','proposal.json','edit.py','build_parts.py')
    return [p for p in sorted(Path(workspace).glob('asset_*'))
        if all((p/name).is_file() for name in ('candidate.ply','scene.blend','report.json'))
        and not any((p/name).exists() for name in markers)]
