"""First saved observation to retained final asset after a robot episode ends."""
from _bootstrap import ROOT
import argparse,hashlib,json
from pathlib import Path
import numpy as np
import trimesh
from evaluate_triangle_distance import metrics
from evaluate_uncalibrated_benchmark import rigid_alignment


def main():
    p=argparse.ArgumentParser(description=__doc__)
    for name in ('episode','initial','output'):p.add_argument('--'+name,type=Path,required=True)
    p.add_argument('--final',type=Path);a=p.parse_args()
    status=json.loads((a.episode/'status.json').read_text())
    if status['state'] not in ('completed','failed','interrupted','stopped'):raise ValueError('Episode still active')
    terminal={}
    for name in ('robot_exit.json','interruption_audit.json'):
        if (a.episode/name).exists():terminal[name]=json.loads((a.episode/name).read_text())
    if not terminal:raise ValueError('Missing independent termination evidence')
    r=json.loads((a.initial/'source_record.json').read_text())
    gauges=[json.loads(s) for s in (a.episode/'evaluation/capture_gauges.jsonl').read_text().splitlines()]
    matches=[g for g in gauges if g.get('capture_key')==r['rgb']]
    if len(matches)!=1:raise ValueError('Ambiguous first capture identity')
    reference=a.episode/'evaluation/canonical_reference.ply';gt=trimesh.load(reference,force='mesh',process=False)
    a.output.mkdir(parents=True,exist_ok=False);rows=[]
    for label,asset in [('first_saved_observation_replay',a.initial),('retained_final_agent_asset',a.final)]:
        if asset is None:
            rows.append(dict(stage=label,status='no_final_mesh'));continue
        report=json.loads((asset/'report.json').read_text());pred=trimesh.load(asset/'candidate.ply',force='mesh',process=False)
        gauge=np.asarray(matches[0]['T_object_camera'])@np.linalg.inv(report['T_reference_camera'][0]);pred.apply_transform(gauge)
        raw=metrics(pred,gt,n=20000,closest_backend='open3d');align,trace=rigid_alignment(pred,gt);pred.apply_transform(align)
        aligned=metrics(pred,gt,n=20000,closest_backend='open3d')
        detail=dict(raw=raw,aligned=aligned,T_evaluation_prediction_aligned=(align@gauge).tolist(),alignment_trace=trace,
            input_sha256={str(p):hashlib.sha256(p.read_bytes()).hexdigest() for p in [asset/'candidate.ply',asset/'report.json',reference]},
            GT_after_termination_only=True,scale_fit=False)
        (a.output/(label+'.json')).write_text(json.dumps(detail,indent=2))
        row=dict(stage=label,status='evaluated',asset=str(asset.resolve()),photos=len(report['T_reference_camera']),
            surface_mm=aligned['symmetric_distance_mm']['mean'],precision_2mm=aligned['precision_at_2mm'],
            coverage_2mm=aligned['recall_at_2mm'],f2=aligned['fscore_at_2mm'],coverage_5mm=aligned['recall_at_5mm'])
        rows.append(row);print(json.dumps(row),flush=True)
    turns=[json.loads(s) for s in (a.episode/'harness/turns.jsonl').read_text().splitlines()]
    cost=dict(cli_decisions=len(turns),recorded_uncached_input_tokens=sum((t.get('usage') or {}).get('input_tokens',0)-(t.get('usage') or {}).get('cached_input_tokens',0) for t in turns),
        recorded_output_tokens=sum((t.get('usage') or {}).get('output_tokens',0) for t in turns),
        calls_without_usage=sum(not t.get('usage') for t in turns),recorded_cli_elapsed_s=sum(t.get('elapsed_s',0) for t in turns),
        whole_episode_wall_time_s=terminal.get('robot_exit.json',{}).get('wall_time_s'))
    summary=dict(episode=str(a.episode.resolve()),episode_state=status['state'],rows=rows,cost=cost,terminal_evidence=terminal,
        scope='Initial is an offline reconstruction of the first saved photo with original mask and identity camera gauge, not an agent-generated initial mesh. Final is the actual retained agent asset. Cost covers the whole episode. Incomplete runs remain incomplete.',
        model_requests=0,full_asset_accepted=None)
    (a.output/'results.json').write_text(json.dumps(summary,indent=2))


if __name__=='__main__':main()
