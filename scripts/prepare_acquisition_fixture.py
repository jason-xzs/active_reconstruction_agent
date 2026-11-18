"""Declare a matched post-grasp simulator initialization, NOT a grasp fallback.

Offline evaluator object state is used only to initialize the simulator fixture.
It is never copied into observations, reconstruction records or controller tools.
"""
from _bootstrap import ROOT
import argparse,hashlib,json
from pathlib import Path


def main():
    p=argparse.ArgumentParser();p.add_argument('--source',type=Path,required=True);p.add_argument('--output',type=Path,required=True);a=p.parse_args()
    source=a.source.resolve();read=lambda f:json.loads((source/f).read_text())
    if not read('robot_exit.json')['process_wait_completed'] or not read('evaluation/grasp_diagnostic.json')['grasp_lift_observed']:
        raise ValueError('Require an exited, independently verified real Codex grasp prefix')
    protocol=read('acquisition_protocol.json');step=protocol['activation_step']
    captures=[json.loads(l) for l in (source/'sensor_views/capture_proprioception.jsonl').read_text().splitlines()]
    captures=[r for r in captures if r['physics_step']==step];state=captures[0]['robot_state'];rgbs={r['rgb'] for r in captures}
    records=[];mask_evidence=[]
    for f in sorted((source/'unknown_workspace').glob('capture_[0-9][0-9].json')):
        for row in json.loads(f.read_text())['views']:
            if row['rgb'] not in rgbs:continue
            result_path=f.with_name(f.stem+'_result.json')
            results=json.loads(result_path.read_text())
            result=next(r for r in results if r['id']==row['id'])
            if result.get('mask_source')!='agent_RGB_prompts_SAM2' or result.get('GT_used') is not False or result.get('camera_extrinsics_used') is not False:
                raise ValueError('Require recorded pose-free mask provenance, not an invented copy label')
            records.append(dict({k:v for k,v in row.items() if k!='prompt'},mask_source=result['mask_source']))
            mask_evidence.append(dict(path=str(result_path),sha256=hashlib.sha256(result_path.read_bytes()).hexdigest(),view_id=row['id']))
    if {r['source_camera'] for r in records}!={'top','wrist_right'} or len(records)!=2:raise ValueError('Require the first simultaneous held pair')
    from policy.unknown_rotation_grid import framing_issues
    if framing_issues(records):raise ValueError('Shared fixture needs valid initial framing')
    trajectory=[json.loads(l) for l in (source/'evaluation/object_trajectory.jsonl').read_text().splitlines()]
    pose=min(trajectory,key=lambda r:abs(r['step']-step))
    if abs(pose['step']-step)>8:raise ValueError('Missing nearby recorded initialization pose')
    commands={'left':.08,'right':.08}
    for row in read('actions.json'):
        if row['before']['physics_step']>step:break
        action=row['action']
        if action['tool']=='set_gripper':commands[action['arm']]=action['opening_m']
    gauges=[json.loads(l) for l in (source/'evaluation/capture_gauges.jsonl').read_text().splitlines()]
    gauges=[r for r in gauges if r.get('capture_key') in rgbs]
    hashes={r[k]:hashlib.sha256(Path(r[k]).read_bytes()).hexdigest() for r in records for k in ['rgb','depth_npy','mask_npy']}
    result=dict(protocol='matched_post_grasp_acquisition_v1',object_name='cube',source_episode=str(source),source_step=step,
        source_grasp_verified=True,robot_state=state,gripper_commands=commands,initial_T_world_object=pose['T_world_object'],
        source_object_state_step=pose['step'],seed_records=records,seed_gauges=gauges,seed_file_sha256=hashes,seed_mask_provenance=mask_evidence,
        canonical_reference=str(source/'evaluation/canonical_reference.ply'),
        scope='Acquisition-only ablation. Same initialized robot/object configuration, zero velocities, common real captured seed pair; contact solver state is not restored. NOT a new full grasp episode. Object state is simulator initialization only, never online policy input.')
    if all(name+'_joint_targets_rad' in state and name+'_joint_velocities_rad_s' in state for name in ('left','right')) and 'root_velocity_world' in pose:
        result.update(protocol='matched_post_grasp_acquisition_v2',initial_root_velocity_world=pose['root_velocity_world'],
            gripper_commands={name:state[name+'_gripper_command_m'] for name in ('left','right')},
            scope='Acquisition-only ablation. Restore measured joint states/velocities AND recorded actuator targets, object state/velocity for declared initialization; contact solver cache is not restored. No new grasp claimed. Object state never enters online policy.')
    a.output.parent.mkdir(parents=True,exist_ok=True)
    if a.output.exists():raise ValueError('Preserve prior initialization fixture')
    a.output.write_text(json.dumps(result,indent=2));print(json.dumps(dict(source_step=step,seed_views=len(records),scope=result['scope'])))


if __name__=='__main__':main()
