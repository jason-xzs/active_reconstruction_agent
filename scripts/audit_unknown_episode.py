"""Post-episode evaluator; never runs inside the observation/control context."""
from _bootstrap import ROOT
import argparse,hashlib,json
from pathlib import Path
import numpy as np


def audit_acquisition_fixture(episode):
    from scipy.spatial.transform import Rotation
    episode=Path(episode);manifest=json.loads((episode/'source_manifest.json').read_text())
    command=manifest['command'];path=Path(command[command.index('--acquisition-fixture')+1])
    fixture=json.loads(path.read_text());initial=json.loads((episode/'evaluation/fixture_initial_robot_state.json').read_text())
    trajectory=[json.loads(l) for l in (episode/'evaluation/object_trajectory.jsonl').read_text().splitlines()]
    def object_at(step):return np.asarray(min(trajectory,key=lambda r:abs(r['step']-step))['T_world_object'])
    first=object_at(initial['physics_step']);expected=np.asarray(fixture['initial_T_world_object'])
    translation=float(np.linalg.norm(first[:3,3]-expected[:3,3]));angle=float(np.degrees(Rotation.from_matrix(first[:3,:3]@expected[:3,:3].T).magnitude()))
    relative=np.linalg.inv(np.asarray(initial['left_hand_pose_world']))@first;drifts=[]
    for row in json.loads((episode/'actions.json').read_text()):
        state=row.get('after')
        if not state:continue
        current=np.linalg.inv(np.asarray(state['left_hand_pose_world']))@object_at(state['physics_step'])
        drifts.append(dict(step=state['physics_step'],translation_m=float(np.linalg.norm(current[:3,3]-relative[:3,3])),
            angle_deg=float(np.degrees(Rotation.from_matrix(current[:3,:3]@relative[:3,:3].T).magnitude()))))
    valid=bool(hashlib.sha256(path.read_bytes()).hexdigest()==manifest['initialization_fixture_sha256'] and
        fixture['source_grasp_verified'] and translation<.002 and angle<2 and drifts and
        all(d['translation_m']<.008 and d['angle_deg']<10 for d in drifts))
    result=dict(physical_fixture_valid=valid,initial_translation_error_m=translation,initial_rotation_error_deg=angle,
        object_to_hand_drift=drifts,GT_read=True,online_feedback_allowed=False,new_grasp_executed=False,
        scope='Offline validity of declared post-grasp initialization and retained holding; not a new grasp or grasp success-rate metric')
    (episode/'evaluation/acquisition_fixture_diagnostic.json').write_text(json.dumps(result,indent=2));return result


def audit_workflow(episode, grasp_proof):
    """Fast terminal audit: inspect saved artifacts, not the agent's prose."""
    from sensing.uncalibrated_input import reconstruction_camera_counts
    episode=Path(episode).resolve()
    meta=json.loads((episode/'metadata.json').read_text())
    inputs=episode/'unknown_workspace/inputs.json'
    records=json.loads(inputs.read_text())['records'] if inputs.exists() else []
    counts=reconstruction_camera_counts(records)
    summary_path=episode/'harness/summary.json'
    summary=json.loads(summary_path.read_text()) if summary_path.exists() else {}
    asset=Path(summary['latest_asset']).resolve() if summary.get('latest_asset') else None
    if asset is not None and not asset.is_relative_to(episode):
        raise ValueError('Final asset must belong to this episode')
    report=json.loads((asset/'report.json').read_text()) if asset and (asset/'report.json').exists() else {}
    current=bool(report and inputs.exists() and report.get('input_manifest_sha256')==hashlib.sha256(inputs.read_bytes()).hexdigest())
    ids=report.get('fused_view_ids',[])
    valid_ids=all(type(i) is int and 0<=i<len(records) for i in ids)
    fused=reconstruction_camera_counts([records[i] for i in ids]) if current and valid_ids else None
    checks=dict(physical_lift=bool(grasp_proof.get('grasp_lift_observed')),
        workflow_finished=bool(meta.get('workflow_completed')),both_cameras_saved=all(counts.values()),
        current_input_asset=current,valid_fused_indices=bool(valid_ids and ids),
        corrective_attempt=meta.get('corrective_rounds',0)>0)
    role=meta.get('artifact_role','full_robot_episode')
    if role=='acquisition_only_continuation':
        checks.pop('physical_lift');checks['physical_fixture_valid']=audit_acquisition_fixture(episode)['physical_fixture_valid']
    result=dict(checks=checks,protocol_verified=all(checks.values()),
        failure_reasons=[name for name,value in checks.items() if not value],
        captured_sensor_views=counts,fused_sensor_views=fused,
        dual_camera_fusion_verified=bool(fused and all(fused.values())),
        full_asset_accepted=None,acceptance_status='not_assessed',
        artifact_role=role,new_grasp_executed=role!='acquisition_only_continuation',
        scope='Independent post-episode workflow checks; saved/fused inputs are distinct. This is not asset quality acceptance or a paper grasp-success metric.')
    (episode/'evaluation/workflow_audit.json').write_text(json.dumps(result,indent=2))
    return result


def audit_grasp(episode):
    from geometry.held_motion_audit import relative_motion,confirmed_lift
    episode=Path(episode);actions=json.loads((episode/'actions.json').read_text())
    trajectory=[json.loads(line) for line in (episode/'evaluation/object_trajectory.jsonl').read_text().splitlines()]
    summaries=[]
    for r in actions:
        if r['action']['tool']!='move_arm' or r['action']['arm']!='left' or not r.get('after'):continue
        before=r['before'];after=r['after']
        delta_hand=np.asarray(after['left_hand_pose_world'])[:3,3]-np.asarray(before['left_hand_pose_world'])[:3,3]
        if delta_hand[2]<.03 or after['left_gripper_opening_m']>.075:continue
        start=min(trajectory,key=lambda p:abs(p['step']-before['physics_step']))
        end=min(trajectory,key=lambda p:abs(p['step']-after['physics_step']))
        motion=relative_motion(before['left_hand_pose_world'],after['left_hand_pose_world'],start['T_world_object'],end['T_world_object'])
        summaries.append(dict(physics_step=after['physics_step'],**motion,
            confirmed=confirmed_lift(motion,after['left_gripper_opening_m'])))
    result=dict(grasp_lift_observed=any(r['confirmed'] for r in summaries),candidates=summaries,
        protocol_version='rigid_relative_hand_object_v2',
        evaluator_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
        GT_read=True,online_feedback_allowed=False,scope='Post-episode physical diagnostic, not a paper grasp-success metric')
    existing=episode/'evaluation/grasp_diagnostic.json'
    if existing.exists() and 'protocol_version' not in json.loads(existing.read_text()):
        historical=episode/'evaluation/grasp_diagnostic_legacy_translation_only.json'
        if historical.exists() and historical.read_bytes()!=existing.read_bytes():raise ValueError('Conflicting historical grasp evidence')
        historical.write_bytes(existing.read_bytes())
    (episode/'evaluation/grasp_diagnostic.json').write_text(json.dumps(result,indent=2));return result


def main():
    p=argparse.ArgumentParser();p.add_argument('--episode',type=Path,required=True);p.add_argument('--publish-library',type=Path)
    a=p.parse_args();result=audit_grasp(a.episode)
    if (a.episode/'unknown_workspace').exists():
        result['workflow_audit']=audit_workflow(a.episode,result)
    if a.publish_library:
        from harness.experience import publish_grasp_example,publish_reconstruction_example
        result['experience']=publish_grasp_example(a.episode,a.publish_library)
        result['reconstruction_experience']=publish_reconstruction_example(a.episode,a.publish_library)
    print(json.dumps(result))


if __name__=='__main__':main()
