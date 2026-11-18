"""Build the current result index from the curated catalog and measured files."""
from _bootstrap import ROOT
from datetime import datetime
from zoneinfo import ZoneInfo
import json,os
from runtime.artifact_archive import atomic_json
from runtime.result_paths import resolve_artifact
from evaluation.result_index import render_index


def read(path):
    path=resolve_artifact(path)
    return json.loads(path.read_text()) if path.is_file() else {}


def main():
    rows=[]
    for entry in read(ROOT/'configs/result_catalog.json')['results']:
        path=ROOT/entry['path'];meta=read(path/'metadata.json')
        surface=read(path/'triangle_surface_metrics.json');lpips=read(path/'lpips.json')
        parts=read(path/'part_metrics.json')
        rows.append(dict(entry,name=path.name,episode_status=meta.get('episode_status','not_run'),
            surface_mean_mm=surface.get('symmetric_distance_mm',{}).get('mean'),
            surface_f2=surface.get('fscore_at_2mm'),lpips=lpips.get('mean_lpips_alex'),
            predicted_parts=parts.get('predicted_parts'),matched_parts=parts.get('matched_parts'),
            files={name:os.path.relpath(path/name,ROOT/'outputs') for name in
                ('mesh.glb','scene.blend','closed_loop.mp4','asset_comparison.mp4','geometry_comparison.png','metadata.json','part_metrics.json','curated_manifest.json') if (path/name).is_file()}))
    budget=read(ROOT/'outputs/_control/api_budget.json')
    report={'updated_at':datetime.now(ZoneInfo('Asia/Shanghai')).isoformat(),
        'catalog':'configs/result_catalog.json','main':rows,
        'cumulative_API_usage':{k:budget.get(k) for k in ('attempts','reported_tokens','unknown_responses')},
        'archive_map':'archive/locations.json'}
    atomic_json(ROOT/'outputs/results.json',report)
    (ROOT/'outputs/README.md').write_text(render_index(ROOT/'outputs',report))
    print(f'Indexed {len(rows)} current results; no generation/API calls.')


if __name__=='__main__':main()
