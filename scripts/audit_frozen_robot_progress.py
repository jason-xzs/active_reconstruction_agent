"""Recompute coverage on retained robot stages after termination, without models.

Incomplete/interrupted episodes stay incomplete. CLI time is not total episode
time; stage timestamps inferred from file mtimes are deliberately not used.
"""
from _bootstrap import ROOT
import argparse,csv,hashlib,json
from pathlib import Path
import numpy as np
import trimesh
from evaluate_triangle_distance import metrics
from evaluate_uncalibrated_benchmark import rigid_alignment


STAGES={
    'drill_full_resume':['asset_00_pose_recovery','asset_01_pose_recovery','asset_02_pose_recovery'],
    'clamp_full_feedback':['asset_00_pose_recovery','asset_01','asset_02_pose_recovery'],
}


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--root',type=Path,required=True)
    p.add_argument('--output',type=Path,required=True)
    a=p.parse_args();a.output.mkdir(parents=True,exist_ok=False);rows=[]
    for name,stages in STAGES.items():
        ep=a.root/name;status=json.loads((ep/'status.json').read_text())
        if status['state'] not in ('completed','failed','interrupted','stopped'):
            raise ValueError('Original episode has not terminated')
        inputs=json.loads((ep/'unknown_workspace/inputs.json').read_text())['records']
        gauges=[json.loads(s) for s in (ep/'evaluation/capture_gauges.jsonl').read_text().splitlines()]
        matches=[g for g in gauges if g.get('capture_key')==inputs[0]['rgb']]
        if len(matches)!=1:raise ValueError('Ambiguous first-camera evaluation gauge')
        gt=trimesh.load(ep/'evaluation/canonical_reference.ply',force='mesh',process=False)
        turns=[json.loads(s) for s in (ep/'harness/turns.jsonl').read_text().splitlines()]
        usage={k:sum((t.get('usage') or {}).get(k,0) or 0 for t in turns) for k in ('input_tokens','cached_input_tokens','output_tokens')}
        cost=dict(cli_invocations=len(turns),recorded_cli_elapsed_s=sum(t.get('elapsed_s',0) for t in turns),
            recorded_uncached_input_tokens=usage['input_tokens']-usage['cached_input_tokens'],output_tokens=usage['output_tokens'],
            unreported_usage_calls=sum(not t.get('usage') for t in turns),
            scope='Whole retained episode, not attributable to individual stage or provider request count')
        for stage in stages:
            asset=ep/'unknown_workspace'/stage;report=json.loads((asset/'report.json').read_text())
            pred=trimesh.load(asset/'candidate.ply',force='mesh',process=False)
            gauge=np.asarray(matches[0]['T_object_camera'])@np.linalg.inv(np.asarray(report['T_reference_camera'][0]))
            pred.apply_transform(gauge);raw=metrics(pred,gt,closest_backend='open3d')
            align,trace=rigid_alignment(pred,gt);pred.apply_transform(align)
            aligned=metrics(pred,gt,closest_backend='open3d')
            detail=dict(raw_first_camera_gauge=raw,rigid_aligned_shape=aligned,
                T_evaluation_prediction_aligned=(align@gauge).tolist(),alignment_stages=trace,
                mesh_sha256=hashlib.sha256((asset/'candidate.ply').read_bytes()).hexdigest(),
                GT_evaluation_only=True,no_scale_fit=True,episode_state=status['state'],full_asset_accepted=None)
            (a.output/f'{name}_{stage}.json').write_text(json.dumps(detail,indent=2))
            row=dict(object=name.split('_full_')[0],stage=stage,photos=len(report['T_reference_camera']),
                fused_views=len(report['fused_view_ids']),surface_distance_mm=aligned['symmetric_distance_mm']['mean'],
                missing_surface_distance_mm=aligned['gt_to_pred_distance_mm']['mean'],
                precision_2mm=aligned['precision_at_2mm'],coverage_2mm=aligned['recall_at_2mm'],f2=aligned['fscore_at_2mm'],
                precision_5mm=aligned['precision_at_5mm'],coverage_5mm=aligned['recall_at_5mm'],
                episode_state=status['state'],asset=str(asset),cost=cost)
            rows.append(row);print(json.dumps(row),flush=True)
            (a.output/'results_partial.json').write_text(json.dumps(rows,indent=2))
    scope='Offline retained-stage comparison, no new robot run. Coverage is the fraction of full reference surface within tolerance; it is not camera angular coverage. Initial is the first retained reconstruction, not the first observation. Thresholds are diagnostics, not overall asset acceptance.'
    (a.output/'results.json').write_text(json.dumps(dict(scope=scope,model_requests=0,rows=rows),indent=2))
    with (a.output/'table.csv').open('w') as f:
        fields=[k for k in rows[0] if k!='cost'];w=csv.DictWriter(f,fieldnames=fields);w.writeheader()
        w.writerows({k:v for k,v in r.items() if k!='cost'} for r in rows)


if __name__=='__main__':main()
