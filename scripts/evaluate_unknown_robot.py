"""Independent post-run robot task and frozen mesh audit. Never online feedback."""
from _bootstrap import ROOT
import argparse,hashlib,json
from pathlib import Path
import numpy as np
import trimesh
from evaluate_triangle_distance import metrics
from evaluate_uncalibrated_benchmark import rigid_alignment
from sensing.uncalibrated_input import reconstruction_camera_counts


def main():
    p=argparse.ArgumentParser();p.add_argument('--episode',type=Path,required=True)
    p.add_argument('--asset',type=Path,required=True);p.add_argument('--output',type=Path,required=True)
    p.add_argument('--offline-replay',action='store_true')
    p.add_argument('--prefix-replay',action='store_true',help='Evaluate a retained earlier asset on its exact chronological capture prefix')
    p.add_argument('--inputs',type=Path,help='Explicit frozen replay masks; acquired RGB-D identities must remain unchanged')
    a=p.parse_args()
    if a.prefix_replay and not (a.offline_replay and a.inputs):
        raise ValueError('Prefix evaluation requires an explicit offline replay manifest')
    meta=json.loads((a.episode/'metadata.json').read_text())
    exit_record=json.loads((a.episode/'robot_exit.json').read_text())
    if not exit_record['process_wait_completed']:raise ValueError('Wait for the original simulator to exit before evaluation')
    proof=json.loads((a.episode/'evaluation/grasp_diagnostic.json').read_text())
    report=json.loads((a.asset/'report.json').read_text())
    source_inputs=a.episode/'unknown_workspace/inputs.json'
    inputs=a.inputs or source_inputs
    records=json.loads(inputs.read_text())['records']
    if a.inputs:
        if not a.offline_replay:raise ValueError('Alternative masks are an offline replay, not the original robot export')
        original=json.loads(source_inputs.read_text())['records']
        identity=lambda rows:[{k:r[k] for k in ('id','rgb','depth_npy','intrinsics','source_camera')} for r in rows]
        expected=original[:len(records)] if a.prefix_replay else original
        if a.prefix_replay and not 2<=len(records)<len(original):raise ValueError('Expected a strict acquired prefix with at least two views')
        if identity(records)!=identity(expected):raise ValueError('Replay changed acquired sensor evidence')
    counts=reconstruction_camera_counts(records)
    camera_contract_met=all(counts.values())
    inputs_current=report.get('input_manifest_sha256')==hashlib.sha256(inputs.read_bytes()).hexdigest()
    source=records[0]
    gauges=[json.loads(s) for s in (a.episode/'evaluation/capture_gauges.jsonl').read_text().splitlines()]
    first=[r for r in gauges if r.get('capture_key')==source['rgb']]
    if not first:first=[r for r in gauges if r['view_id']==source['id']]
    if len(first)!=1:raise ValueError('Ambiguous evaluator capture identity')
    gauge=np.array(first[0]['T_object_camera'])@np.linalg.inv(np.array(report['T_reference_camera'][0]))
    pred=trimesh.load(a.asset/'candidate.ply',force='mesh',process=False);pred.apply_transform(gauge)
    reference=a.episode/'evaluation/canonical_reference.ply';gt=trimesh.load(reference,force='mesh',process=False)
    raw=metrics(pred,gt,closest_backend='open3d');alignment,stages=rigid_alignment(pred,gt);pred.apply_transform(alignment);aligned=metrics(pred,gt,closest_backend='open3d')
    aligned['protocol']='Additional shape-only rigid alignment; no scale fitting. Raw first-camera gauge metrics retained.'
    result=dict(grasp_lift_observed=proof['grasp_lift_observed'],
        tool_workflow_finished=meta.get('tool_workflow_completed',meta.get('workflow_completed',False)),
        captured_sensor_views=counts,reconstruction_camera_contract_met=camera_contract_met,
        final_asset_uses_latest_inputs=inputs_current,
        fused_sensor_views=reconstruction_camera_counts([records[i] for i in report['fused_view_ids']]) if inputs_current else None,
        corrective_rounds=meta.get('corrective_rounds',0),
        complete_robot_task_verified=bool(proof['grasp_lift_observed'] and meta.get('workflow_completed') and camera_contract_met and inputs_current and meta.get('corrective_rounds',0)>0 and not a.offline_replay and meta.get('artifact_role')!='acquisition_only_continuation'),
        artifact_role='offline_backend_replay_not_robot_result' if a.offline_replay else meta.get('artifact_role','frozen_agent_export'),
        raw_first_camera_gauge=raw,rigid_aligned_shape=aligned,alignment_stages=stages,
        prediction_sha256=hashlib.sha256((a.asset/'candidate.ply').read_bytes()).hexdigest(),
        reconstruction_inputs=str(inputs),input_manifest_sha256=hashlib.sha256(inputs.read_bytes()).hexdigest(),
        chronological_prefix_replay=bool(a.prefix_replay),
        evaluator_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
        full_asset_accepted=None,acceptance_status='not_assessed',GT_evaluation_only=True,
        scope='Physical grasp is a validity diagnostic, not a paper success-rate metric. Inferred/hidden geometry is retained in shape error.')
    a.output.write_text(json.dumps(result,indent=2))
    print(json.dumps(dict(robot_task=result['complete_robot_task_verified'],raw_mm=raw['symmetric_distance_mm']['mean'],
        aligned_mm=aligned['symmetric_distance_mm']['mean'],aligned_F2=aligned['fscore_at_2mm'])))


if __name__=='__main__':main()
