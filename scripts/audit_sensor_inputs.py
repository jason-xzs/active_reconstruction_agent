"""Audit recorded agent inputs; evaluate pose error separately, after a run.

Never called by perception, the policy, checkpoint selection or reconstruction.
"""
from _bootstrap import ROOT
import argparse,json
from collections import Counter
from pathlib import Path
import numpy as np
from scipy.spatial.transform import Rotation


def audit(source):
    from runtime.result_paths import resolve_sensor_path
    metadata_path=source/'metadata.json'
    if metadata_path.exists():
        metadata=json.loads(metadata_path.read_text())
        mode=metadata['sensor_mode'];mode_source='episode_metadata'
    else:
        # An abruptly stopped simulator may not write its final metadata.
        # Audit the retained inputs against the explicit launch declaration;
        # never infer RGB merely from the absence of depth files.
        launch=json.loads((source/'source_manifest.json').read_text())['command']
        modes=[launch[i+1] for i,value in enumerate(launch[:-1]) if value=='--sensor-mode']
        if not modes or any(m not in ('rgb','top_rgbd','rgbd') for m in modes):
            raise ValueError('Missing unambiguous sensor-mode declaration for failed run')
        mode=modes[-1];mode_source='explicit_launch_command_after_incomplete_episode_metadata'
        metadata=json.loads((source/'source_manifest.json').read_text())
    observations=[json.loads(line) for line in (source/'observations.jsonl').read_text().splitlines() if line.strip()]
    archived=sorted((source/'vision/requests').glob('*_observe.json'))
    request_files=archived or sorted((source/'vision').glob('request_*.json'))
    manipulation_files=sorted((source/'manipulation/vision/requests').glob('*_observe.json'))
    tagged=[('reconstruction',p) for p in request_files]+[('manipulation',p) for p in manipulation_files]
    requests=[(context,json.loads(p.read_text())) for context,p in tagged]
    errors=[];depths=Counter();poses=Counter();masks=Counter()
    camera_counts={'reconstruction':Counter(),'manipulation':Counter()}
    for context,packet in requests:
        if set(packet)-{'op','records','hand_pose','phase','ground','initialize','gripper_opening_m','observation_sequence','allow_grounding'}:
            errors.append('Unexpected perception packet field')
        if 'allow_grounding' in packet and type(packet['allow_grounding']) is not bool:
            errors.append('Invalid grounding policy')
        sequence=packet.get('observation_sequence')
        if sequence is not None and (type(sequence) is not int or sequence<1):errors.append('Invalid observation sequence')
        for record in packet['records']:
            camera_counts[context][record['camera']]+=1
            declared=metadata.get('grasp_cameras' if context=='manipulation' else 'reconstruction_cameras')
            if declared and record['camera'] not in declared:
                errors.append('Forbidden camera in '+context+' perception')
            if set(record)-{'camera','rgb','depth_npy','camera_pos_xyz','camera_quat_wxyz','intrinsics','step','timestamp_s','observation_sequence','robot_grippers','robot_state_step'}:
                errors.append('Unexpected raw observation field')
            if 'robot_grippers' in record:
                if record.get('robot_state_step')!=record.get('step'):errors.append('Unsynchronized robot state')
                for robot in record['robot_grippers']:
                    if (set(robot)-{'arm','hand_pose_world','finger_positions_m','arm_link_poses_world'} or robot.get('arm') not in ('left','right')):
                        errors.append('Unexpected robot state field')
                    hand=np.asarray(robot.get('hand_pose_world',[]));fingers=np.asarray(robot.get('finger_positions_m',[]))
                    if hand.shape!=(4,4) or fingers.shape!=(2,) or not np.isfinite(hand).all() or not np.isfinite(fingers).all():
                        errors.append('Invalid measured robot state')
                    for link in robot.get('arm_link_poses_world',{}).values():
                        pose=np.asarray(link)
                        if pose.shape!=(4,4) or not np.isfinite(pose).all():errors.append('Invalid measured arm link pose')
            if record.get('observation_sequence')!=sequence:errors.append('Observation/request sequence mismatch')
            if record.get('depth_npy'):
                depths[record['camera']]+=1
                if mode=='rgb' or (mode=='top_rgbd' and record['camera']!='top'):errors.append('Forbidden sensor depth')
    for r in observations:
        poses[r.get('object_pose_source')]+=1;masks[r.get('mask_source')]+=1
        if r.get('object_pose_source') not in ('visual_tracking','visually_validated_hand_prior','calibrated_multiview_initialization'):
            errors.append('Unapproved object pose provenance')
        if r.get('mask_source')!='SAM2.1_RGB_prediction':errors.append('Unexpected segmentation provenance')
        camera=r.get('camera')
        if r.get('perception_context')=='manipulation' and r.get('reconstruction_eligible'):
            errors.append('Manipulation map record marked reconstruction eligible')
        if camera=='wrist_left' and r.get('reconstruction_eligible'):
            errors.append('Manipulation camera marked reconstruction eligible')
        if camera in ('top','wrist_right') and r.get('camera_role')=='manipulation_only':
            errors.append('Reconstruction camera marked manipulation only')
        depth_path=r.get('depth_npy')
        if depth_path:
            # When request snapshots remain, the packet loop above is the
            # authoritative counter. Compact runs have no snapshots, so the
            # observation ledger supplies the same count without doubling it.
            if not request_files:depths[camera]+=1
            resolved=resolve_sensor_path(depth_path,source)
            if not resolved.is_file():errors.append('Missing recorded depth path')
        rgb_path=r.get('rgb')
        if rgb_path:
            resolved=resolve_sensor_path(rgb_path,source)
            if not resolved.is_file():errors.append('Missing recorded RGB path')
    depth_files=list((source/'vision'/'depth').glob('*.npy'))
    if mode=='rgb' and depth_files:errors.append('RGB run has stored sensor depth')
    return {'sensor_mode':mode,'sensor_mode_source':mode_source,'episode_metadata_present':metadata_path.exists(),'valid':not errors,'errors':sorted(set(errors)),
        'perception_packets':len(requests),
        'perception_cameras_by_context':{k:dict(v) for k,v in camera_counts.items()},
        'request_archive':('ordered_calls' if archived else 'legacy_latest_per_step' if request_files else 'compact_observation_ledger'),
        'model_observations':len(observations),
        'depth_records_by_camera':dict(depths),'depth_files':len(depth_files),
        'estimated_pose_sources':dict(poses),'predicted_mask_sources':dict(masks),
        'scope':'Audits recorded process inputs and provenance; not a proof of segmentation or pose accuracy.'}


def tracking_metrics(source):
    reference=source/'evaluation'/'reference_frame.json'
    if not reference.exists():return {'available':False}
    conversion=np.array(json.loads(reference.read_text())['reference_to_reconstruction'])
    truth=[json.loads(x) for x in (source/'evaluation'/'object_trajectory.jsonl').read_text().splitlines()]
    estimates=[json.loads(x) for x in (source/'perception.jsonl').read_text().splitlines()]
    steps=np.array([r['step'] for r in truth]);rows=[]
    for r in estimates:
        if not r.get('initialized'):continue
        i=int(np.argmin(abs(steps-r['step'])))
        if abs(steps[i]-r['step'])>4:continue
        actual=np.array(truth[i]['T_world_object'])@np.linalg.inv(conversion)
        estimated=np.array(r['estimated_object_pose'])
        delta=np.linalg.inv(actual)@estimated
        rows.append({'step':r['step'],'translation_mm':float(np.linalg.norm(delta[:3,3])*1000),
            'reference_step':int(steps[i]),'reference_step_offset':int(steps[i]-r['step']),
            'rotation_deg':float(np.degrees(Rotation.from_matrix(delta[:3,:3]).magnitude())),
            'estimated_source':r.get('tracking_source'),'tracking_valid':r.get('tracking_valid')})
    positions=np.array([np.array(r['T_world_object'])[:3,3] for r in truth])
    result={'available':bool(rows),'protocol':'Offline only, fixed initial visual frame; no trajectory alignment/ICP or controller feedback.',
        'samples':len(rows),'maximum_physical_lift_mm':float((positions[:,2].max()-positions[0,2])*1000),
        'final_physical_lift_mm':float((positions[-1,2]-positions[0,2])*1000),'samples_detail':rows}
    for key in ('translation_mm','rotation_deg'):
        values=np.array([r[key] for r in rows])
        if len(values):result[key]={'mean':float(values.mean()),'median':float(np.median(values)),'p95':float(np.quantile(values,.95)),'max':float(values.max())}
    exact=[r for r in rows if r['reference_step_offset']==0]
    result['exact_timestamp']={'samples':len(exact),'protocol':'Only identical physics steps; no temporal interpolation or fitted alignment.'}
    for key in ('translation_mm','rotation_deg'):
        values=np.array([r[key] for r in exact])
        if len(values):result['exact_timestamp'][key]={'mean':float(values.mean()),'median':float(np.median(values)),
            'p95':float(np.quantile(values,.95)),'max':float(values.max())}
    result['legacy_nearest_timestamp_warning']='Top-level statistics permit a four-step timestamp mismatch, which can inflate errors during motion. Use exact_timestamp for synchronized accuracy; its smaller sample set does not cover every frame.'
    return result


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--source',type=Path,required=True);a=p.parse_args()
    if (a.source/'status.json').exists():
        state=json.loads((a.source/'status.json').read_text())
        if state['state'] in ('running','queued','waiting_key'):raise SystemExit('Run must finish before independent offline audit')
    elif not ((a.source/'robot_exit.json').exists() and
              json.loads((a.source/'robot_exit.json').read_text()).get('process_wait_completed')):
        raise SystemExit('Missing evidence that the directly launched robot process has exited')
    report=audit(a.source);tracking=tracking_metrics(a.source)
    (a.source/'input_audit.json').write_text(json.dumps(report,indent=2))
    (a.source/'evaluation'/'tracking_metrics.json').write_text(json.dumps(tracking,indent=2))
    print(json.dumps({'inputs':report,'offline_tracking':{k:v for k,v in tracking.items() if k!='samples_detail'}},indent=2))
    raise SystemExit(0 if report['valid'] else 2)
