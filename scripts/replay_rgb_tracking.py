"""Compare held RGB tracking on a fixed recorded trajectory, without new API calls.

Both variants start at the same recorded postclosure visual estimate. Masks are
cached predictions and landmarks are recomputed from clean pregrasp RGB. This
is a controlled perception replay, not a rerun of grasping or active motion.
"""
from _bootstrap import ROOT
import argparse, copy, hashlib, json, os, subprocess, sys, time
from pathlib import Path
import numpy as np
from PIL import Image


def replay_episode_map(source,output):
    """Run production map bootstrap/tracking on one episode's causal RGB."""
    from sensing.visual_perception import ImagePerception
    from sensing.vision_geometry import transform
    started=time.monotonic();(output/'vision').mkdir(exist_ok=True)
    raw=(source/'vision/observed_records.jsonl').read_bytes()
    records=[json.loads(s) for s in raw.decode().splitlines()]
    initial=[r for r in records if r['phase']=='pregrasp'];first=min(initial,key=lambda r:r['step'])
    engine=ImagePerception.__new__(ImagePerception);engine.output=output;engine.mode='rgb'
    engine.origin=np.asarray(first['object_pos_xyz']);engine.episode_chain=None
    engine.map_bootstrap_records={(r['step'],r['camera']):r for r in initial}
    engine.initialize_episode_rgb_map()
    if engine.episode_chain is None:raise ValueError('Current-episode map bootstrap failed: '+engine.episode_map_report['reason'])
    held={}
    for r in records:
        if r['phase']=='held' and r['camera'] in ('wrist_left','wrist_right'):
            held.setdefault(r['step'],{})[r['camera']]=r
    if min(held)<=max(r['step'] for r in initial):raise ValueError('Held stream overlaps static bootstrap')
    accepted=0
    for index,(step,packet) in enumerate(sorted(held.items()),1):
        rows=list(packet.values());r=packet.get('wrist_right',rows[0])
        prior=transform(r['object_pos_xyz'],r['object_quat_wxyz'])
        pose,audit=engine.track_episode_rgb_map(rows,[np.load(x['mask_npy']) for x in rows],prior)
        accepted+=pose is not None
        result={'step':step,'initialized':pose is not None,'tracking_valid':pose is not None,
            'estimated_object_pose':pose.tolist() if pose is not None else prior.tolist(),
            'tracking_source':'anchored_current_episode_RGB_map' if pose is not None else 'rejected'}
        with (output/'perception.jsonl').open('a') as log:log.write(json.dumps(result)+'\n')
        if index%20==0:print(json.dumps({'frames':index,'accepted':accepted,'step':step}),flush=True)
    protocol={'accepted':accepted,'frames':len(held),'elapsed_s':time.monotonic()-started,
        'API_calls':0,'GT_used_for_tracking':False,'sensor_depth_used':False,'prior_instance_map_used':False,
        'source_observations_sha256':hashlib.sha256(raw).hexdigest(),
        'frozen_proposals_sha256':hashlib.sha256((output/'vision/episode_map_registration.jsonl').read_bytes()).hexdigest(),
        'scope':'Same recorded episode; production map bootstrap and tracker, cached predicted masks and recorded pose priors. No old MVS/instance map is loaded. Not new autonomous physics.'}
    (output/'protocol.json').write_text(json.dumps(protocol,indent=2))
    # Evaluation starts only after all estimates have been frozen.
    (output/'evaluation').mkdir()
    for name in ('reference_frame.json','object_trajectory.jsonl'):(output/'evaluation'/name).symlink_to(source/'evaluation'/name)
    from audit_sensor_inputs import tracking_metrics
    metrics=tracking_metrics(output)
    metrics['scope']='Accepted proposals only; reference timestamps within four physics steps, no fitted trajectory alignment.'
    (output/'evaluation/tracking_metrics.json').write_text(json.dumps(metrics,indent=2))
    (output/'status.json').write_text(json.dumps({'state':'completed','scope':protocol['scope'],'quality_pass':False}))
    print(json.dumps(protocol),flush=True)
    return 0


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--source',type=Path,required=True)
    parser.add_argument('--output',type=Path,required=True)
    parser.add_argument('--device',default='cuda:2')
    parser.add_argument('--relocalization',action='store_true',help='Include independently grounded multiview recovery branch')
    parser.add_argument('--start-before-closure',action='store_true',help='Start at the last saved preclosure RGB pose, before contact-induced object displacement')
    parser.add_argument('--current-episode-map',action='store_true',help='Rebuild the current episode map and use the production anchored tracker; no old MVS map')
    parser.add_argument('--frozen-child',action='store_true',help=argparse.SUPPRESS)
    args=parser.parse_args();source=args.source.resolve();output=args.output.resolve()
    if json.loads((source/'status.json').read_text())['state'] not in ('completed','failed','stopped','interrupted'):
        raise ValueError('Source trajectory must be ended')
    if not args.frozen_child:
        output.mkdir(parents=True,exist_ok=False)
        from preflight_runner import snapshot_source
        command=[sys.executable,str(ROOT/'scripts/replay_rgb_tracking.py'),'--source',str(source),
                 '--output',str(output),'--device',args.device,'--frozen-child']
        if args.relocalization:command.append('--relocalization')
        if args.start_before_closure:command.append('--start-before-closure')
        if args.current_episode_map:command.append('--current-episode-map')
        code_root,command=snapshot_source(output,command)
        result=subprocess.run(command,cwd=code_root)
        if result.returncode:
            (output/'status.json').write_text(json.dumps({'state':'failed','exit_code':result.returncode,
                'reason':'Frozen tracking child failed; inspect captured stderr. No quality conclusion.'}))
        from preflight_runner import retire_execution_copy
        retire_execution_copy(output)
        return result.returncode
    started=time.monotonic()
    (output/'status.json').write_text(json.dumps({'state':'running','phase':'RGB_only_tracking_replay','pid':os.getpid()}))
    if args.current_episode_map:return replay_episode_map(source,output)
    from sensing.rgb_correspondence import RGBCorrespondence
    from sensing.visual_perception import ImagePerception
    from sensing.vision_geometry import image_features, stereo_features
    pregrasp=json.loads((source/'pregrasp.json').read_text())
    if any(r.get('depth_npy') for r in pregrasp):raise ValueError('RGB-only replay required')
    states=[json.loads(s) for s in (source/'perception.jsonl').read_text().splitlines()]
    recorded_masks={(r['step'],r['camera']):r['mask_npy'] for r in map(json.loads,(source/'vision/observed_records.jsonl').read_text().splitlines())}
    initial=next(r for r in states if r.get('initialized'))
    frame=np.array(initial['estimated_object_pose']);origin=frame[:3,3]
    images=[np.array(Image.open(r['rgb']).convert('RGB')) for r in pregrasp]
    masks=[np.load(r['mask_npy']) for r in pregrasp]
    matcher=RGBCorrespondence(args.device)
    matcher.triangulate(pregrasp,images,masks,origin);matcher.set_frame(frame)
    features=[image_features(im,m) for im,m in zip(images,masks)]
    points,desc=stereo_features(pregrasp,features,frame)
    held_by_step={};preclosure_by_step={};duplicate_steps=[]
    for row in states:
        path=source/'vision'/f"request_{row['step']:06d}.json"
        if path.exists():
            packet=json.loads(path.read_text())
            if row.get('initialized') and packet.get('phase')=='held':
                # The original IPC stores only one request/mask file per step.
                # If regular tracking and a grounded capture share a step,
                # only the LAST packet is recoverable; do not replay it twice.
                if row['step'] in held_by_step:duplicate_steps.append(row['step'])
                held_by_step[row['step']]=(row,packet)
            elif row.get('initialized') and packet.get('phase')=='pregrasp':
                preclosure_by_step[row['step']]=(row,packet)
    held=[held_by_step[step] for step in sorted(held_by_step)]
    if len(held)<2:raise ValueError('Need a held trajectory after postclosure visual initialization')
    first,first_packet=held[0]
    if args.start_before_closure:
        before=[step for step in preclosure_by_step if step<first['step']]
        if not before:raise ValueError('No recorded preclosure state')
        first,first_packet=preclosure_by_step[max(before)]
        held=[(first,first_packet)]+held
    engines={}
    variants=['baseline','bounded_RGB_innovation']
    if args.relocalization:variants.append('bounded_RGB_with_relocalization')
    for variant in variants:
        directory=output/variant;(directory/'vision/masks').mkdir(parents=True)
        e=ImagePerception.__new__(ImagePerception)
        e.output=directory;e.mode='rgb';e.target='recorded target';e.device=args.device
        e.pose=np.array(first['estimated_object_pose']);e.origin=origin.copy()
        e.hand_object=np.linalg.inv(np.array(first_packet['hand_pose']))@e.pose
        e.cloud=np.load(source/'vision/initial_visual_hull.npy')
        e.initial_surface=np.array(initial['surface_center_xyz']);e.envelope=json.loads((source/'vision/initial_geometry.json').read_text())
        e.map_points=points.copy();e.map_descriptors=desc.copy();e.initial_packets=[];e.calls=0;e.require_ground=False;e.shape_assessment=None
        e.rgb_matcher=copy.copy(matcher);e.rgb_matcher.last_method=None;e.rgb_matcher.last_pose_checks=[]
        e.ground=lambda records,**kwargs:{}
        def segment(record,image,prior,grounding):
            path=Path(recorded_masks[(record['step'],record['camera'])])
            if not path.is_absolute():path=source/path
            return np.load(path),1. # cached prediction; score does not determine pose acceptance
        e.segment=segment
        engines[variant]=e
    protocol={'source':str(source),'api_calls':0,'GT_used_for_tracking':False,'sensor_depth_used':False,
              'first_held_step':min(held_by_step),'initial_state_step':first['step'],'initial_visual_pose':first['estimated_object_pose'],
              'initialization_phase':first_packet['phase'],'start_before_closure':args.start_before_closure,
              'source_duplicate_steps_using_last_saved_packet':duplicate_steps,
              'recomputed_anchor_landmarks':sum(len(a['world_points']) for a in matcher.anchors),
              'initial_SIFT_map_points':len(points),'variants':list(engines),
              'scope':'Same recorded camera/hand trajectory and cached predicted masks. Each branch evolves its own pose/map/hand prior. The initial visual pose and its phase are recorded above and shared by all branches. Recomputed landmarks and fixed masks mean this does not reproduce every original frontend operation or execute a robot.',
              'source_hashes':{f:hashlib.sha256((source/f).read_bytes()).hexdigest() for f in ['pregrasp.json','perception.jsonl','vision/initial_visual_hull.npy']}}
    (output/'protocol.json').write_text(json.dumps(protocol,indent=2))
    for index,(original,packet) in enumerate(held[1:],1):
        for variant,engine in engines.items():
            os.environ['RGB_TRACKING_GUARD']='1' if variant=='bounded_RGB_innovation' else '0'
            if variant=='bounded_RGB_with_relocalization':os.environ['RGB_TRACKING_GUARD']='1'
            os.environ['RGB_RELOCALIZATION']='1' if variant=='bounded_RGB_with_relocalization' else '0'
            result=engine.update(copy.deepcopy(packet));result.pop('records',None);result.pop('estimated_geometry',None)
            result['step']=original['step']
            with (output/variant/'perception.jsonl').open('a') as log:log.write(json.dumps(result)+'\n')
        if index%10==0 or index==len(held)-1:
            print(json.dumps({'processed_held_packets':index,'total':len(held)-1,'step':original['step'],
                              'elapsed_s':round(time.monotonic()-started,1)}),flush=True)
    # All predicted trajectories are frozen before any reference pose is read.
    protocol['tracking_finished']=True
    protocol['state_hashes']={v:hashlib.sha256((output/v/'perception.jsonl').read_bytes()).hexdigest() for v in engines}
    (output/'protocol.json').write_text(json.dumps(protocol,indent=2))
    from audit_sensor_inputs import tracking_metrics
    accepted_steps={r['step'] for r in json.loads((source/'actions.json').read_text()) if r.get('tool')=='capture_verified_view'}
    summary={}
    for variant in engines:
        directory=output/variant;(directory/'evaluation').mkdir()
        for f in ('reference_frame.json','object_trajectory.jsonl'):
            (directory/'evaluation'/f).symlink_to(source/'evaluation'/f)
        metrics=tracking_metrics(directory)
        (directory/'evaluation/tracking_metrics.json').write_text(json.dumps(metrics,indent=2))
        captures=[r for r in metrics['samples_detail'] if r['step'] in accepted_steps]
        summary[variant]={k:metrics[k] for k in ['samples','translation_mm','rotation_deg']}
        summary[variant]['recorded_capture_steps']=captures
    (output/'comparison.json').write_text(json.dumps({'metrics':summary,'scope':protocol['scope'],
        'GT_read_for_posthoc_evaluation_only':True,'quality_pass':None},indent=2))
    (output/'status.json').write_text(json.dumps({'state':'completed','elapsed_s':time.monotonic()-started}))
    print(json.dumps(summary),flush=True)
    return 0


if __name__=='__main__':raise SystemExit(main())
