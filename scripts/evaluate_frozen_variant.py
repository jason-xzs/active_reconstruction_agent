"""Offline geometry of a frozen native-depth variant, using the existing evaluator."""
from _bootstrap import ROOT
import argparse,hashlib,json
from pathlib import Path
import numpy as np
import trimesh
from sensing.vision_geometry import transform
from evaluate_triangle_distance import metrics
from evaluate_uncalibrated_benchmark import rigid_alignment


def main():
    p=argparse.ArgumentParser();p.add_argument('--case',type=Path,required=True);p.add_argument('--asset',type=Path,required=True)
    p.add_argument('--baseline',action='store_true');p.add_argument('--output',type=Path);a=p.parse_args()
    report=json.loads((a.asset/'report.json').read_text())
    if not report.get('offline_variant_only') and not (a.baseline and a.output):raise ValueError('Original baseline needs explicit --baseline and separate --output')
    selection=json.loads((a.case/'source_selection.json').read_text());source=Path(selection['source'])
    rows=[json.loads(s) for s in (source/'observations.jsonl').read_text().splitlines()];r=rows[selection['selected_record_indices'][0]]
    known=np.linalg.inv(transform(r['object_pos_xyz'],r['object_quat_wxyz']))@transform(r['camera_pos_xyz'],r['camera_quat_wxyz'])
    gauge=known@np.linalg.inv(np.array(report['T_reference_camera'][0]))
    paths=[a.asset/'candidate.ply',a.asset/'report.json',source/'gt_mesh.ply',Path(__file__),ROOT/'scripts/evaluate_triangle_distance.py',ROOT/'scripts/evaluate_uncalibrated_benchmark.py']
    hashes={str(p):hashlib.sha256(p.read_bytes()).hexdigest() for p in paths}
    pred=trimesh.load(a.asset/'candidate.ply',force='mesh',process=False);pred.apply_transform(gauge);gt=trimesh.load(source/'gt_mesh.ply',force='mesh',process=False)
    raw=metrics(pred,gt,closest_backend='open3d');alignment,stages=rigid_alignment(pred,gt);pred.apply_transform(alignment);aligned=metrics(pred,gt,closest_backend='open3d')
    if any(hashlib.sha256(p.read_bytes()).hexdigest()!=hashes[str(p)] for p in paths):raise ValueError('Frozen evaluation source changed')
    result=dict(raw_first_camera_gauge=raw,rigid_aligned_shape=aligned,alignment_stages=stages,input_sha256=hashes,
        T_evaluation_prediction_aligned=(alignment@gauge).tolist(),scale_fit=False,GT_evaluation_only=True,
        scope='Frozen fixed-observation backend variant; no robot completion or asset acceptance claim',full_asset_accepted=None)
    (a.output or a.asset/'offline_evaluation.json').write_text(json.dumps(result,indent=2));print(json.dumps(dict(asset=str(a.asset),aligned_mm=aligned['symmetric_distance_mm']['mean'],F2=aligned['fscore_at_2mm'])))


if __name__=='__main__':main()
