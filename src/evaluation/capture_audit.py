"""Reconcile formal RGB groups and held-capture actions, including clean extra views."""
from collections import Counter


def audit_acquisition_gain(run,mesh,before_step,after_step=None,*,initial_back=False,interval=False):
    """Audit a frozen physical capture using only recorded RGB registration.

    Reads compacted masks from the declared archive when necessary. No
    simulator reference poses/assets or external model calls are involved.
    """
    import hashlib,json,tempfile,zipfile
    from pathlib import Path
    from scipy.spatial.transform import Rotation
    import numpy as np
    from motion.view_evidence import acquisition_gain
    run=Path(run).resolve();mesh=Path(mesh).resolve();archive=None
    status=json.loads((run/'status.json').read_text())
    if status['state'] not in ('completed','failed','stopped','interrupted'):
        raise ValueError('Gain audit requires a finished capture')
    raw=(run/'registration.jsonl').read_bytes()
    rows=[json.loads(line) for line in raw.decode().splitlines() if line]
    rows=[r for r in rows if r.get('registration_valid') is True]
    if not rows:raise ValueError('No registered observations')
    after_step=after_step if after_step is not None else max(r['step'] for r in rows)
    if before_step>=after_step:raise ValueError('Choose a before cutoff earlier than the evaluated observation')
    selected=[r for r in rows if r['step']<=before_step or
        (before_step<r['step']<=after_step if interval else r['step']==after_step)]
    try:
        if (run/'archive.json').exists():
            archive=zipfile.ZipFile((run/json.loads((run/'archive.json').read_text())['archive']).resolve())
        with tempfile.TemporaryDirectory(prefix='acquisition-gain-') as directory:
            root=Path(directory);before=[];after=[];inputs=[]
            for row in selected:
                record=dict(row['source_record']);mask=Path(record['mask_npy'])
                if mask.exists():content=mask.read_bytes()
                elif archive:
                    relative=mask.relative_to(run)
                    matches=[n for n in archive.namelist() if n.endswith('/'+run.name+'/'+str(relative))]
                    if len(matches)!=1:raise ValueError('Archived mask missing or ambiguous')
                    content=archive.read(matches[0])
                else:raise ValueError('Capture mask unavailable')
                digest=hashlib.sha256(content).hexdigest()
                if digest!=row['mask_sha256']:raise ValueError('Registered mask hash changed')
                path=root/(str(row['step'])+'_'+record['camera']+'.npy');path.write_bytes(content)
                pose=np.asarray(row['world_object_pose']);q=Rotation.from_matrix(pose[:3,:3]).as_quat()
                record.update(mask_npy=str(path),tracking_valid=True,registration_valid=True,
                    object_pos_xyz=pose[:3,3].tolist(),object_quat_wxyz=q[[3,0,1,2]].tolist())
                (before if row['step']<=before_step else after).append(record)
                inputs.append({'step':row['step'],'camera':record['camera'],'mask_sha256':digest})
            if not before or not after:raise ValueError('Both before and after registered RGB are required')
            result=acquisition_gain(mesh,before,after,root,initial_back=initial_back)
            return {**result,'run':str(run),'before_step':before_step,'after_step':after_step,
                'acquired_selection':'all_registered_in_interval' if interval else 'final_registered_packet',
                'registration_sha256':hashlib.sha256(raw).hexdigest(),'verified_masks':inputs,'API_calls':0,
                'correspondence_scope':'No new fusion is supplied; foreground and calibrated-ray support only.',
                'boundary':'Offline assessment of recorded acquisition; does not prove the updated runtime controller executed this gate.'}
    finally:
        if archive:archive.close()


def audit_registered_motion(run,reference_run,static_mvs,*,physical_run=None,proposal_name='registration.jsonl'):
    """Freeze live proposals, then evaluate their poses in the initial RGB gauge.

    Exact recorded simulation timestamps only; no pose/scale alignment fitting.
    This function belongs exclusively to offline evaluation, never the worker.
    """
    import hashlib,json
    from pathlib import Path
    import numpy as np
    from scipy.spatial.transform import Rotation
    from sensing.vision_geometry import transform
    run,reference_run,static_mvs=map(Path,(run,reference_run,static_mvs))
    physical_run=Path(physical_run) if physical_run else run
    state=json.loads((physical_run/'status.json').read_text())
    if state.get('state') not in ('completed','failed','stopped','interrupted'):raise ValueError('Freeze only a terminated acquisition')
    proposal=run/proposal_name;raw=proposal.read_bytes()
    rows=json.loads(raw)['rows'] if proposal.suffix=='.json' else [json.loads(line) for line in raw.decode().splitlines() if line.strip()]
    frozen={'proposal_sha256':hashlib.sha256(raw).hexdigest(),'GT_read':False}
    for row in rows:
        for key,path_key in [('rgb_sha256','rgb'),('mask_sha256','mask_npy')]:
            if hashlib.sha256(Path(row['source_record'][path_key]).read_bytes()).hexdigest()!=row[key]:
                raise ValueError('Registration input changed before evaluation')
    (run/'frozen_proposals.json').write_text(json.dumps(frozen,indent=2))
    truth={r['step']:np.asarray(r['T_world_object']) for r in map(json.loads,(physical_run/'evaluation/object_trajectory.jsonl').read_text().splitlines())}
    original={r['step']:np.asarray(r['T_world_object']) for r in map(json.loads,(reference_run/'evaluation/object_trajectory.jsonl').read_text().splitlines())}
    initial=json.loads((static_mvs/'protocol.json').read_text())['records'][0]['source_record']
    anchor=min(original,key=lambda step:abs(step-initial['step']))
    frame=transform(initial['object_pos_xyz'],initial['object_quat_wxyz']);conversion=np.linalg.inv(original[anchor])@frame
    values=[]
    for row in rows:
        if not row['accepted']:continue
        r=row['source_record'];expected=truth[row['step']]@conversion
        measured=transform(r['camera_pos_xyz'],r['camera_quat_wxyz'])@np.linalg.inv(row['T_object_camera'])
        values.append({'step':row['step'],'translation_mm':float(np.linalg.norm(measured[:3,3]-expected[:3,3])*1000),
            'rotation_deg':float(np.degrees(Rotation.from_matrix(measured[:3,:3]@expected[:3,:3].T).magnitude()))})
    metrics={}
    for key in ('translation_mm','rotation_deg'):
        a=np.array([r[key] for r in values]);metrics[key]={k:float(v) for k,v in zip(('median','p90','max'),(np.median(a),np.quantile(a,.9),a.max()))} if len(a) else None
    return {'GT_evaluation_only':True,'GT_used_for_proposals':False,'API_calls':0,'frozen_proposals':frozen,
        'registered':len(values),'frames':len(rows),'metrics_on_accepted':metrics,'rows':values,
        'protocol':'Exact new recorded GT timestamps, initial old RGB-map gauge conversion. No reference-based pose/scale fitting. Differing accepted frame sets are not a controlled trajectory comparison.'}


def audit_grasp_history(root):
    """Inventory retained episodes; evaluate actual closures using offline GT.

    No rate here is a randomized benchmark. Pre-closure failures stay in the
    episode denominator; RGB-D/legacy recordings stay separate from RGB.
    """
    import hashlib,json
    from pathlib import Path
    import numpy as np
    root=Path(root);rows=[];seen=set()
    for base in (root,root/'_archive/runs',root/'_archive/failures',root.parent/'archive/runs'):
        if not base.exists():continue
        for run in sorted(base.iterdir()):
            if (run/'curated_manifest.json').is_file():
                history=json.loads((run/'curated_manifest.json').read_text())['full_history']
                run=root.parent/history
            if run.resolve() in seen:continue
            seen.add(run.resolve())
            if not run.is_dir() or not (run/'metadata.json').is_file():continue
            meta=json.loads((run/'metadata.json').read_text())
            if 'grasp_success' not in meta:continue
            paths={name:run/name for name in ('metadata.json','actions.json','safety.jsonl','evaluation/object_trajectory.jsonl')}
            actions=json.loads(paths['actions.json'].read_text()) if paths['actions.json'].exists() else []
            closures=[a for a in actions if a.get('tool')=='close_gripper']
            verifications=[a for a in actions if a.get('tool')=='verify_grasp']
            safety=[json.loads(line) for line in paths['safety.jsonl'].read_text().splitlines() if line.strip()] if paths['safety.jsonl'].exists() else []
            trajectory=[json.loads(line) for line in paths['evaluation/object_trajectory.jsonl'].read_text().splitlines() if line.strip()] if paths['evaluation/object_trajectory.jsonl'].exists() else []
            gt={r['step']:np.asarray(r['T_world_object'])[:3,3] for r in trajectory};attempts=[]
            for index,closure in enumerate(closures):
                end=closures[index+1]['step'] if index+1<len(closures) else float('inf')
                verification=next((v for v in verifications if closure['step']<=v['step']<end),None)
                item={'closure_step':closure['step'],'reported_outcome':verification.get('outcome') if verification else None,'physical_success':None}
                if verification and gt:
                    baseline=[p[2] for step,p in gt.items() if closure['step']-120<=step<closure['step']]
                    paired=[r for r in safety if verification['step']-144<=r['step']<=verification['step'] and r['step'] in gt]
                    if (baseline and len(paired)>=3 and paired[-1]['step']-paired[0]['step']>=96
                            and verification['step']-paired[-1]['step']<=16
                            and max(b['step']-a['step'] for a,b in zip(paired,paired[1:]))<=16):
                        z=float(np.median(baseline));lift=np.array([gt[r['step']][2]-z for r in paired])
                        widths=np.array([r.get('left_finger_opening_m',float('nan')) for r in paired])
                        distance=np.array([np.linalg.norm(gt[r['step']]-r['left_ee_xyz']) for r in paired])
                        good=(lift>.055)&(widths>.003)&(widths<.079)&(distance<.19)
                        # Require the final 0.8 physics seconds, not one peak.
                        tail=np.array([r['step']>=paired[-1]['step']-96 for r in paired])
                        item.update(physical_success=bool(good[tail].all()),samples=int(tail.sum()),
                            min_lift_mm=float(lift[tail].min()*1000),max_hand_distance_mm=float(distance[tail].max()*1000),
                            minimum_opening_mm=float(widths[tail].min()*1000),maximum_opening_mm=float(widths[tail].max()*1000))
                attempts.append(item)
            held=[r for r in safety if r.get('phase')=='explore' and r['step'] in gt]
            retention=None
            if held and gt:
                start=min(gt);z=gt[start][2]
                retention={'samples':len(held),'above_55mm_fraction':sum(gt[r['step']][2]-z>.055 for r in held)/len(held),
                    'min_lift_mm':float(min(gt[r['step']][2]-z for r in held)*1000)}
            rows.append({'run':str(run),'object':meta.get('object'),'sensor_mode':meta.get('sensor_mode','legacy'),
                'episode_status':meta.get('episode_status'),'failure_reason':meta.get('failure_reason'),
                'reported_grasp_success':meta.get('grasp_success'),'attempts':attempts,'exploration_retention':retention,
                'oracle_attachment':meta.get('oracle_attachment',meta.get('contact_grasp_joint_created')),
                'hashes':{n:hashlib.sha256(p.read_bytes()).hexdigest() for n,p in paths.items() if p.exists()}})
    summary={}
    for mode in sorted({r['sensor_mode'] for r in rows}):
        group=[r for r in rows if r['sensor_mode']==mode];attempts=[a for r in group for a in r['attempts']]
        summary[mode]={'retained_episodes':len(group),'episodes_without_closure':sum(not r['attempts'] for r in group),
            'closures':len(attempts),'reported_successful_verifications':sum(a['reported_outcome']=='proceed' for a in attempts),
            'offline_physical_successes':sum(a['physical_success'] is True for a in attempts),
            'offline_physical_failures':sum(a['physical_success'] is False for a in attempts),
            'offline_unknown':sum(a['physical_success'] is None for a in attempts)}
    return {'summary':summary,'rows':rows,'GT_evaluation_only':True,'GT_used_for_control':False,
        'criterion':'Actual closure; offline physical lift >55 mm, hand distance <190 mm, measured opening 3..79 mm for final >=96 physics steps before verify_grasp.',
        'limitations':'Retained development history only, mixed versions and selected object placements. Missing/deleted episodes are not reconstructed. Not a prospective randomized grasp benchmark or force-closure proof.'}


def audit_capture_groups(observations, actions, metadata):
    groups = {}
    errors = []
    required = {'top', 'wrist_left', 'wrist_right'}
    for row in observations:
        key = (row.get('step'), row.get('phase'))
        groups.setdefault(key, []).append(row.get('camera'))
    for key, cameras in groups.items():
        if set(cameras) != required or len(cameras) != len(required):
            errors.append(f'Incomplete or duplicate camera group: {key}: {cameras}')
    clean = {step for step, phase in groups if phase == 'pregrasp'}
    held = {step for step, phase in groups if phase == 'held'}
    if len(clean) + len(held) != len(groups) or clean & held:
        errors.append('Unknown phase or reused step across phases')
    accepted = [r['step'] for r in actions if r.get('tool') == 'capture_verified_view']
    unproductive = [r['step'] for r in actions if r.get('tool') == 'capture_without_gain']
    if Counter(accepted + unproductive) != Counter(held):
        errors.append('Held observation groups do not match accepted or no-gain capture actions')
    if metadata.get('held_views_accepted') != len(accepted):
        errors.append('Held capture metadata disagrees with observations')
    # Historical `captures` counted one initialization and each held view;
    # the independent second clean pregrasp view was not in that counter.
    expected = len(groups) if metadata.get('capture_count_definition') == 'all_formal_groups' else int(bool(clean)) + len(held)
    if metadata.get('captures') != expected:
        errors.append('Capture counter disagrees with its recorded definition')
    if not clean:
        errors.append('No clean initial capture group')
    return {'passed': not errors, 'errors': errors, 'pregrasp_groups': len(clean),
            'held_groups': len(held), 'all_formal_groups': len(groups),
            'accepted_held_groups':len(accepted),'unproductive_held_groups':len(unproductive),
            'legacy_counter': metadata.get('capture_count_definition') != 'all_formal_groups',
            'scope': 'Observation/action accounting only; no image, geometry, or safety quality claim.'}
