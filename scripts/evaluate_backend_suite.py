"""Evaluate ended frozen-input baseline runs; never invoke any generator."""
from _bootstrap import ROOT
import argparse,hashlib,json,time
from pathlib import Path
import numpy as np
import trimesh
from evaluate_triangle_distance import metrics

def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--source',type=Path,required=True)
    p.add_argument('--runs',type=Path,nargs='+',required=True);p.add_argument('--output',type=Path,required=True)
    p.add_argument('--part-views',type=Path,help='Training cameras.json; audit source body surface coverage, not editable-part success')
    a=p.parse_args()
    frozen=[];rows=[]
    for run in a.runs:
        meta=json.loads((run/'metadata.json').read_text()) if (run/'metadata.json').exists() else {}
        row=dict(run=str(run),episode_status=meta.get('episode_status','not_started'),error=meta.get('error'),full_asset_accepted=False)
        if row['episode_status'] in ('completed','failed') and (run/'mesh.ply').exists():
            row.update(prediction_sha256=hashlib.sha256((run/'mesh.ply').read_bytes()).hexdigest(),
                artifact_status='generated_from_failed_run' if row['episode_status']=='failed' else 'generated',
                failure_preserved=row['episode_status']=='failed')
            frozen.append((run,row))
        else:row['metrics']=None
        rows.append(row)
    a.output.parent.mkdir(parents=True,exist_ok=True)
    a.output.with_suffix('.frozen.json').write_text(json.dumps(rows,indent=2))
    # Only now read independent target geometry. No candidate selected by GT.
    reference=trimesh.load(a.source/'gt_mesh.ply',force='mesh',process=False)
    if a.part_views:
        from evaluate_parts import obj_parts
        from evaluate_assembly_completeness import part_surface_coverage
        source_meta=json.loads((a.source/'metadata.json').read_text())
        parts=obj_parts(Path(source_meta['asset']['reference_mesh']))
        reference_transform=np.array(json.loads((a.source/'evaluation/reference_frame.json').read_text())['reference_to_reconstruction'])
        for part in parts.values():part.apply_transform(reference_transform)
        views=json.loads(a.part_views.read_text())['views']
    for run,row in frozen:
        mesh=trimesh.load(run/'mesh.ply',force='mesh',process=False);row['metrics']=metrics(mesh,reference,n=5000)
        row['mean_error_over_max_extent']=row['metrics']['symmetric_distance_mm']['mean']/1000/max(reference.extents)
        if a.part_views:
            row['source_body_surface_coverage']=part_surface_coverage(mesh,parts,views)
            row['editable_parts_accepted']=False
        print(json.dumps(dict(run=str(run),mean_mm=row['metrics']['symmetric_distance_mm']['mean'],F2=row['metrics']['fscore_at_2mm'])),flush=True)
    a.output.write_text(json.dumps(dict(results=rows,source=str(a.source),no_ICP_or_rescaling=True,
        evaluator_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
        scope='Development backend plumbing/quality diagnostic; sensor-depth and RGB+shared-mask tracks separate. Existing artifacts from ended failed runs are also measured without changing their failure status. Running outputs excluded. Not matched compute or method ranking.'),indent=2))

if __name__=='__main__':main()
