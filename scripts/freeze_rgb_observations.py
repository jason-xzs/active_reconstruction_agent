"""Freeze an acquired RGB prefix, including historically unaccepted camera views.

This is a dataset snapshot, not a successful robot episode. Historical packets
are recovered from saved image calibration, predicted masks and the perception
result at the SAME timestamp; no simulator object pose or evaluation is read.
"""
from _bootstrap import ROOT
import argparse,hashlib,json,shutil
from pathlib import Path
import numpy as np
from sensing.vision_geometry import pose_fields,transform


def freeze_registered_capture(source,output):
    """Export accepted live-map poses and their original RGB; never read GT.

    The previous-instance static map remains an explicit input. Rejected
    registrations cannot be replaced by propagated hand poses.
    """
    source=Path(source).resolve();output=Path(output).resolve()
    if json.loads((source/'status.json').read_text()).get('state') not in ('completed','failed'):
        raise ValueError('Registration export requires a terminated acquisition')
    request=json.loads((source/'vision/requests/000001_initialize_known_rgb_map.json').read_text())
    static=Path(request['observations']);mvs=Path(request['mvs'])
    protocol=json.loads((mvs/'protocol.json').read_text())
    if protocol.get('sensor_depth_used') is not False or protocol.get('GT_used_for_generation') is not False:
        raise ValueError('Static map lacks RGB-only provenance')
    data=(static/'observations.jsonl').read_bytes()
    if hashlib.sha256(data).hexdigest()!=protocol.get('source_observations_sha256'):
        raise ValueError('Static map observations changed')
    records=[r for r in map(json.loads,data.decode().splitlines())
        if r['phase']=='pregrasp' and r['object_pose_source']=='visual_static_reference_consensus']
    proposal=source/'registration.jsonl';raw=proposal.read_bytes();rows=[json.loads(s) for s in raw.decode().splitlines()]
    for row in rows:
        r=dict(row['source_record'])
        for key,path in [('rgb_sha256','rgb'),('mask_sha256','mask_npy')]:
            if hashlib.sha256(Path(r[path]).read_bytes()).hexdigest()!=row[key]:raise ValueError('Registered RGB or mask changed')
        if not row['accepted']:continue
        if row.get('registration_valid') is not True or row['audit'].get('accepted') is not True:
            raise ValueError('Inconsistent registration acceptance')
        pose=transform(r['camera_pos_xyz'],r['camera_quat_wxyz'])@np.linalg.inv(row['T_object_camera'])
        r.update(**pose_fields(pose),object_pose_source='visual_tracking',tracking_valid=True,pose_registration_verified=True,
            RGB_pose_validation={'status':'incremental_landmarks_heldout','independent_holdout_pass':True,
                'correlated_incremental_map':True,'report':str(proposal)},
            registration_method='Causal anchored RGB landmark map with held-out reprojection',
            registration_scope='Known-instance online pose proposal; not GT accuracy or autonomous system success.')
        records.append(r)
    if not any(r['phase']=='held' for r in records):raise ValueError('No accepted held registrations')
    if any(r.get('depth_npy') or r.get('mask_source')!='SAM2.1_RGB_prediction' for r in records):
        raise ValueError('Registered snapshot refuses depth and non-predicted masks')
    output.mkdir(parents=True,exist_ok=False);(output/'vision').mkdir()
    shutil.copy2(static/'vision/initial_geometry.json',output/'vision/initial_geometry.json')
    text=''.join(json.dumps(r)+'\n' for r in records);(output/'observations.jsonl').write_text(text)
    report={'source':str(source),'static_RGB_source':str(static),'snapshot_kind':'registered_physical_turn_known_instance_ablation',
        'clean_reference_keys':json.loads((static/'snapshot.json').read_text())['clean_reference_keys'],
        'GT_read':False,'sensor_depth_used':False,'API_calls':0,'new_autonomous_agent_episode':False,
        'proposal_sha256':hashlib.sha256(raw).hexdigest(),'observations_sha256':hashlib.sha256(text.encode()).hexdigest(),
        'accepted_held':sum(r['accepted'] for r in rows),'rejected_held':sum(not r['accepted'] for r in rows)}
    (output/'snapshot.json').write_text(json.dumps(report,indent=2))
    (output/'status.json').write_text(json.dumps({'state':'completed','scope':'Frozen RGB evidence, not quality or system success'}))
    return report


def freeze(source,output,through_step):
    source=Path(source).resolve();output=Path(output).resolve();output.mkdir(parents=True,exist_ok=False)
    published=[json.loads(x) for x in (source/'observations.jsonl').read_text().splitlines() if x.strip()]
    from sensing.clean_reference_selection import clean_reference_keys
    clean_keys,clean_audit=clean_reference_keys([r for r in published if r['step']<=through_step],source/'vision')
    (output/'clean_reference_audit.json').write_text(json.dumps(clean_audit,indent=2))
    states=[json.loads(x) for x in (source/'perception.jsonl').read_text().splitlines() if x.strip()]
    records=[];seen=set()
    # A successful stationary bootstrap may publish earlier retained packets.
    # Their pose becomes available at initialization, not at image capture time.
    initialized_at=next((s['step'] for s in states if s.get('initialized') and s.get('tracking_valid') and 'estimated_object_pose' in s),None)
    published_recovered=[]
    for original in published:
        key=(original['step'],original['camera'])
        available=original.get('available_after_step',original['step'])
        if original.get('object_pose_source')=='calibrated_multiview_initialization':
            if initialized_at is None:continue
            available=max(available,initialized_at)
        if available>through_step or original['step']>through_step or key in seen:continue
        if not original.get('tracking_valid') or not original.get('target_visible'):continue
        if original.get('depth_npy'):raise ValueError('Snapshot refuses sensor depth')
        if original.get('mask_source')!='SAM2.1_RGB_prediction':raise ValueError('Unapproved published mask source')
        if not Path(original['mask_npy']).exists():raise ValueError('Published observation mask is missing')
        record=dict(original,available_after_step=available,clean_geometry_reference=key in clean_keys,
            recovered_from_published_observation=True)
        records.append(record);seen.add(key);published_recovered.append(list(key))
    # Legacy storage retained only the last request/mask at each step. New
    # archives also retain the sequence so a state is paired with its own call.
    recoverable={s.get('observation_sequence',('legacy_step',s['step'])):s for s in states}
    for state in recoverable.values():
        step=state['step']
        if step>through_step or not state.get('tracking_valid') or 'estimated_object_pose' not in state:continue
        sequence=state.get('observation_sequence')
        request=(source/'vision/requests'/f'{sequence:06d}_observe.json') if sequence is not None else (source/'vision'/f'request_{step:06d}.json')
        packet=json.loads(request.read_text())
        if packet['phase']!='pregrasp' and not state.get('held'):continue
        for raw in packet['records']:
            key=(raw['step'],raw['camera'])
            if key in seen:continue
            suffix=f'_{raw["observation_sequence"]:06d}' if raw.get('observation_sequence') is not None else ''
            mask=source/'vision/masks'/f'{step:06d}_{raw["camera"]}{suffix}.npy'
            if raw.get('depth_npy'):raise ValueError('Snapshot refuses sensor depth')
            if not mask.exists():continue
            seen.add(key)
            record=dict(raw,**pose_fields(np.array(state['estimated_object_pose'])),
                mask_npy=str(mask),mask_source='SAM2.1_RGB_prediction',
                object_pose_source=state['tracking_source'],tracking_valid=True,
                tracking_confidence=state['tracking_confidence'],phase=packet['phase'],sensor_mode='rgb',
                target_visible=True,clean_geometry_reference=key in clean_keys,recovered_from_timestamp_matched_perception=True)
            records.append(record)
    if not records:raise ValueError('No causally acquired RGB observations')
    from sensing.mask_corrections import apply_mask_corrections
    records=apply_mask_corrections(records,source,through_step)
    (output/'vision').mkdir();shutil.copy2(source/'vision/initial_geometry.json',output/'vision/initial_geometry.json')
    data=''.join(json.dumps(r)+'\n' for r in records);(output/'observations.jsonl').write_text(data)
    report={'source':str(source),'through_step':through_step,'records':len(records),
        'published_recovered_keys':published_recovered,'observations_sha256':hashlib.sha256(data.encode()).hexdigest(),'snapshot_kind':'acquired_RGB_dataset_prefix',
        'clean_reference_keys':clean_keys,
        'robot_episode_success_implied':False,'historical_recovery':True,'sensor_depth_used':False,'GT_read':False,
        'extra_views':'Includes valid tracked frames acquired during motion, not just motion-goal accepted keyframes. Compare budgets explicitly. Only published clean_reference_keys may hard-carve silhouettes; pregrasp alone does not imply unoccluded.'}
    (output/'snapshot.json').write_text(json.dumps(report,indent=2));(output/'status.json').write_text(json.dumps({'state':'completed','scope':'dataset_freeze_only'}))
    return report


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--source',type=Path,required=True);p.add_argument('--output',type=Path,required=True);p.add_argument('--through-step',type=int)
    p.add_argument('--registered-capture',action='store_true',help='Export a terminated known-instance live RGB-map capture')
    a=p.parse_args()
    if a.registered_capture == (a.through_step is not None):p.error('Choose --through-step or --registered-capture')
    print(json.dumps(freeze_registered_capture(a.source,a.output) if a.registered_capture else freeze(a.source,a.output,a.through_step)))
