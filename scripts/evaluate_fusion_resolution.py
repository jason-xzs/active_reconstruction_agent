"""Offline evaluation of completed fixed-pose resolution cells; no model feedback."""
from _bootstrap import ROOT
import argparse,csv,hashlib,json
from pathlib import Path
import numpy as np
import trimesh
from evaluate_triangle_distance import metrics
from evaluate_uncalibrated_benchmark import rigid_alignment
from sensing.vision_geometry import transform


def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--root',type=Path,required=True)
    p.add_argument('--benchmark-root',type=Path,required=True)
    p.add_argument('--output',type=Path,required=True);a=p.parse_args()
    jobs=sorted(a.root.glob('*/*'))
    if len(jobs)!=12 or any(json.loads((p/'status.json').read_text())['state']!='completed' for p in jobs):
        raise ValueError('All twelve generation cells must terminate before evaluation')
    a.output.mkdir(parents=True,exist_ok=False);rows=[]
    for job in jobs:
        name=job.parent.name;asset=job/'asset';report=json.loads((asset/'report.json').read_text())
        selection=json.loads((a.benchmark_root/name/'source_selection.json').read_text())
        source=Path(selection['source']);records=[json.loads(s) for s in (source/'observations.jsonl').read_text().splitlines()]
        first=records[selection['selected_record_indices'][0]]
        known=np.linalg.inv(transform(first['object_pos_xyz'],first['object_quat_wxyz']))@transform(first['camera_pos_xyz'],first['camera_quat_wxyz'])
        gauge=known@np.linalg.inv(report['T_reference_camera'][0])
        pred=trimesh.load(asset/'candidate.ply',force='mesh',process=False);pred.apply_transform(gauge)
        gt=trimesh.load(source/'gt_mesh.ply',force='mesh',process=False)
        raw=metrics(pred,gt,n=20000,closest_backend='open3d');align,trace=rigid_alignment(pred,gt);pred.apply_transform(align)
        aligned=metrics(pred,gt,n=20000,closest_backend='open3d')
        detail=dict(object=name,cell=job.name,asset=str(asset),raw=raw,aligned=aligned,
            T_evaluation_prediction_aligned=(align@gauge).tolist(),alignment_trace=trace,
            extent_error_mm=((pred.extents-gt.extents)*1000).tolist(),
            source_sha256={str(p):hashlib.sha256(p.read_bytes()).hexdigest() for p in [asset/'candidate.ply',asset/'report.json',source/'gt_mesh.ply']},
            reference_used_only_after_all_predictions_frozen=True,scale_fitted=False,default_selected=False)
        (a.output/f'{name}_{job.name}.json').write_text(json.dumps(detail,indent=2))
        row=dict(object=name,cell=job.name,**report['surface_fusion_parameters'],
            surface_mm=aligned['symmetric_distance_mm']['mean'],precision_2mm=aligned['precision_at_2mm'],
            coverage_2mm=aligned['recall_at_2mm'],f2=aligned['fscore_at_2mm'],coverage_5mm=aligned['recall_at_5mm'],
            triangles=report['triangles'],fusion_s=report['elapsed_s'])
        rows.append(row);print(json.dumps(row),flush=True)
        (a.output/'results_partial.json').write_text(json.dumps(rows,indent=2))
    (a.output/'results.json').write_text(json.dumps(dict(rows=rows,scope='Two-factor frozen-pose TSDF sensitivity; not full-system C1/C2 evidence or GT-selected default'),indent=2))
    with (a.output/'table.csv').open('w') as f:
        writer=csv.DictWriter(f,fieldnames=list(rows[0]));writer.writeheader();writer.writerows(rows)


if __name__=='__main__':main()
