"""Render new RGB while physically replaying a recorded robot joint trajectory.

No API action decisions are made. Optional known RGB-D continuation uses one
fresh identity grounding, followed by local registration. Source measured joints are interpolated as actuator
targets, not teleported states. The target body evolves under contact physics;
its pose is only written by the independent evaluation recorder. This is an
acquisition ablation, not a new autonomous Agent episode.
"""
from _bootstrap import ROOT
from project_paths import WORKSPACE
import argparse,bisect,hashlib,json,os,sys,time
from pathlib import Path
ACTIVE_OUTPUT=None
ACTIVE_PERCEPTION=None


def write_capture_video(output):
    """Show recorded physical images, without presenting offline models as live."""
    import imageio.v2 as imageio,numpy as np,matplotlib
    from PIL import Image,ImageDraw,ImageFont
    output=Path(output);packets=output/'vision/packets.jsonl'
    if not packets.exists():return
    rows=[json.loads(line) for line in packets.read_text().splitlines()]
    if not rows:return
    font=ImageFont.truetype(str(Path(matplotlib.get_data_path())/'fonts/ttf/DejaVuSans.ttf'),18)
    with imageio.get_writer(output/'capture.mp4',fps=12,codec='libx264',quality=8) as writer:
        for packet in rows:
            frame=Image.new('RGB',(1536,448),'white');draw=ImageDraw.Draw(frame)
            step=packet['records'][0]['step']
            draw.text((15,8),f"Known-instance physical continuation | step {step} | {packet['motion_goal']}",fill='black',font=font)
            for index,record in enumerate(packet['records'][:3]):
                im=Image.open(record['rgb']).convert('RGB');im.thumbnail((512,384));frame.paste(im,(512*index,35))
                draw.text((512*index+12,418),record['camera'],fill='black',font=font)
            writer.append_data(np.array(frame))
        for _ in range(24):writer.append_data(np.array(frame))
    frame.save(output/'capture_preview.png')


def static_orbit(args,kit_args):
    """Controlled static RGB-D diagnostic, with no robot planning or API calls."""
    global ACTIVE_OUTPUT
    import subprocess
    output=args.output.resolve()
    if not args.frozen_child:
        from preflight_runner import snapshot_source,retire_execution_copy
        output.mkdir(parents=True,exist_ok=False)
        command=[sys.executable,str(ROOT/'scripts/replay_robot_capture.py'),'--static-orbit','--object',args.object,'--output',str(output),'--frozen-child',*kit_args]
        if args.suspended_fixture:command.append('--suspended-fixture')
        frozen,command=snapshot_source(output,command)
        result=subprocess.run(command,cwd=frozen,env=dict(os.environ,RECONSTRUCTION_WORKSPACE=str(WORKSPACE)))
        state_path=output/'status.json'
        state=json.loads(state_path.read_text()) if state_path.exists() else {}
        if result.returncode:
            state_path.write_text(json.dumps({'state':'failed','reason':'static_capture_child_failed',
                'child_exit_code':result.returncode,'last_periodic_status':state}))
        retire_execution_copy(output)
        return result.returncode
    ACTIVE_OUTPUT=output;os.environ['AGENT_OFFLINE_ONLY']='1'
    (output/'status.json').write_text(json.dumps({'state':'running','phase':'static_camera_diagnostic','pid':os.getpid()}))
    protocol={'API_calls':0,'new_agent_episode':False,'robot_reexecuted':False,'sensor_depth_used':True,
        'target_geometry_used_for_reconstruction':False,'target_pose_used_for_reconstruction':False,
        'static_scene_assumed':True,'world_frame':'Calibrated table origin (0,0,0.75), not the target pose',
        'mask_source':'Measured points within predeclared central tabletop workspace; no semantic/instance truth masks',
        'suspended_fixture':args.suspended_fixture,
        'scope':'Unrestricted diagnostic camera around stationary object in Isaac Sim. Optional gravity-disabled suspension supplies all-around observations without grasping. Not physically reachable wrist-camera exploration or a fair autonomous-system baseline.'}
    (output/'protocol.json').write_text(json.dumps(protocol,indent=2))
    sys.argv=[str(ROOT/'src/simulation.py'),'--robot-policy','candidate','--grasp-policy-input','legacy-geometry',
        '--headless','--enable_cameras','--no-api','--sensor-mode','rgbd',
        '--object',args.object,'--output-dir',str(output),'--camera-width','512','--camera-height','512',
        '--kit_args=--/renderer/multiGpu/enabled=false',*kit_args]
    import simulation as app
    import numpy as np,torch,imageio.v2 as imageio
    from sensing.vision_geometry import transform
    from sensing.perception_client import refresh_rendered_cameras
    sim=app.sim_utils.SimulationContext(app.sim_utils.SimulationCfg(use_fabric=False,dt=1/120,render_interval=4,device='cpu'))
    from isaacsim.core.simulation_manager import SimulationManager
    SimulationManager.enable_fabric(False)
    cfg=app.SceneCfg(num_envs=1,env_spacing=2.,replicate_physics=True)
    if args.suspended_fixture:
        # Fixture initialization belongs to acquisition, not reconstruction.
        # The reconstructor receives measured depth in the calibrated world
        # frame; it is never given this initial target transform or target CAD.
        cfg.object.init_state.pos=(0.,0.,1.12)
        cfg.object.spawn.rigid_props.disable_gravity=True
        # This is an acquisition upper-bound diagnostic. Remove the robot
        # occluders explicitly instead of using semantic truth to erase their
        # pixels or silently confusing arm geometry with the target surface.
        cfg.left_robot=None;cfg.right_robot=None;cfg.left_wrist_camera=None;cfg.wrist_camera=None;cfg.camera_housing=None
    scene=app.InteractiveScene(cfg);sim.reset();scene.reset()
    robots=[] if args.suspended_fixture else [scene['left_robot'],scene['right_robot']];hands=[];fingers=[]
    for name,robot in zip(('left_robot','right_robot'),robots):
        entity=app.SceneEntityCfg(name,joint_names=['panda_joint.*'],body_names=['panda_hand']);entity.resolve(scene)
        hands.append(entity.body_ids[0]);fingers.append(robot.find_joints('panda_finger_joint.*')[0])
    for _ in range(240):
        for robot in robots:robot.set_joint_position_target(robot.data.default_joint_pos)
        scene.write_data_to_sim();sim.step();scene.update(1/120)
    camera=scene['top_camera'];origin=np.array([0.,0.,.75]);focus=np.array([0.,0.,1.12 if args.suspended_fixture else .82]);records=[]
    (output/'inputs').mkdir()
    grippers=[{'arm':name,'hand_pose_world':transform(robot.data.body_pos_w[0,hand].cpu().numpy(),robot.data.body_quat_w[0,hand].cpu().numpy()).tolist(),
        'finger_positions_m':robot.data.joint_pos[0,ids].cpu().numpy().astype(float).tolist()}
        for name,robot,hand,ids in zip(('left','right'),robots,hands,fingers)]
    # Freeze physics for the scan. Only this external diagnostic camera moves.
    elevations=(-60.,-30.,0.,30.,60.) if args.suspended_fixture else (15.,40.,65.)
    for index,(elevation,azimuth) in enumerate((e,a) for e in elevations for a in range(0,360,30)):
        e,a=np.radians([elevation,azimuth]);eye=focus+.34*np.array([np.cos(e)*np.cos(a),np.cos(e)*np.sin(a),np.sin(e)])
        camera.set_world_poses_from_view(torch.tensor(eye[None],device=sim.device,dtype=torch.float32),torch.tensor(focus[None],device=sim.device,dtype=torch.float32))
        refresh_rendered_cameras(sim,[camera])
        rgb=app.rgb_np(camera.data.output['rgb'][0]);depth=app.depth_np(camera.data.output['distance_to_image_plane'][0])
        k=camera.data.intrinsic_matrices[0].cpu().numpy();pos=camera.data.pos_w[0].cpu().numpy();q=camera.data.quat_w_ros[0].cpu().numpy();pose=transform(pos,q)
        yy,xx=np.indices(depth.shape);pc=np.stack([(xx-k[0,2])*depth/k[0,0],(yy-k[1,2])*depth/k[1,1],depth],axis=-1)
        world=pc@pose[:3,:3].T+pos
        mask=np.isfinite(depth)&(depth>.03)&(depth<4)&(np.abs(world[:,:,0])<.14)&(np.abs(world[:,:,1])<.14)&(world[:,:,2]>(.99 if args.suspended_fixture else .751))&(world[:,:,2]<(1.25 if args.suspended_fixture else 1.02))
        prefix=output/'inputs'/f'view_{index:02d}';imageio.imwrite(str(prefix)+'.png',rgb);np.save(str(prefix)+'_depth.npy',depth);np.save(str(prefix)+'_mask.npy',mask)
        record={'camera':f'scan_{index:02d}','physical_sensor':'external_diagnostic_camera','step':240,'timestamp_s':2.,'observation_sequence':index,
            'camera_pos_xyz':pos.tolist(),'camera_quat_wxyz':q.tolist(),'intrinsics':[float(k[0,0]),float(k[1,1]),float(k[0,2]),float(k[1,2])],
            'rgb':str(prefix)+'.png','depth_npy':str(prefix)+'_depth.npy','mask_npy':str(prefix)+'_mask.npy','mask_source':'measured_workspace_crop',
            'robot_grippers':grippers,'robot_state_step':240,'object_pos_xyz':origin.tolist(),'object_quat_wxyz':[1,0,0,0],
            'robot_free_capture':args.suspended_fixture,
            'object_pose_source':'calibrated_static_workspace_frame','static_scene_assumed':True,'phase':'pregrasp','sensor_mode':'rgbd',
            'tracking_valid':True,'registration_valid':False,'quality_pass':False}
        records.append(record)
        (output/'observations.jsonl').write_text(''.join(json.dumps(r)+'\n' for r in records))
        print(json.dumps({'view':index,'foreground_pixels':int(mask.sum()),'azimuth':azimuth,'elevation':elevation}),flush=True)
    metadata={'episode_status':'completed','object':args.object,'object_scale':app.args_cli.object_scale,'sensor_mode':'rgbd',
        'API_calls':0,'new_agent_episode':False,'robot_reexecuted':False,'method':'static_calibrated_RGBD_orbit_diagnostic',
        'quality_accepted':False,'GT_used_for_generation':False,'static_scene_assumed':True,'views':len(records),'protocol':'protocol.json'}
    (output/'metadata.json').write_text(json.dumps(metadata,indent=2));(output/'status.json').write_text(json.dumps({'state':'completed','quality_pass':False}))
    # Reference geometry/pose is accessed only after acquisition is frozen, in
    # the existing independent evaluation writer; never used to aim or crop.
    evaluation=app.SimulationEvaluation(scene['object'],output,args.object,app.args_cli.object_scale)
    frame=np.eye(4);frame[:3,3]=origin;evaluation.initialize(frame);evaluation.record(240)
    app.simulation_app.close(wait_for_replicator=False,skip_cleanup=True)
    return 0


def main():
    global ACTIVE_OUTPUT,ACTIVE_PERCEPTION
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--source',type=Path)
    parser.add_argument('--output',type=Path,required=True)
    parser.add_argument('--static-orbit',action='store_true',help='Zero-API diagnostic: calibrated free camera around a stationary tabletop object; NOT a robot trajectory or autonomous grasp')
    parser.add_argument('--suspended-fixture',action='store_true',help='With --static-orbit only: disable target gravity in a fixed diagnostic workspace to observe its underside; NOT robot manipulation')
    parser.add_argument('--object',choices=['teddy','cube','doll'],default='teddy')
    parser.add_argument('--stop-step',type=int,default=3400)
    parser.add_argument('--save-start-step',type=int,default=1000)
    parser.add_argument('--dense-from-step',type=int,default=2400)
    parser.add_argument('--stride',type=int,default=8)
    parser.add_argument('--turn-start',type=int,help='Replace the historical suffix with a locally planned observed holding turn')
    parser.add_argument('--turn-tilt',type=float,default=-35.)
    parser.add_argument('--turn-yaw',type=float,help='Absolute holding yaw for a recorded nonzero-orientation continuation')
    parser.add_argument('--registration-depth',type=Path,help='Previous measured RGB-D model; one bounded fresh identity grounding then live depth registration, not a new autonomous trial')
    parser.add_argument('--turn-prior',type=Path,help='Explicit recorded RGB hand-object prior; never simulator object pose')
    parser.add_argument('--registration-mvs',type=Path,help='Enable causal live RGB-map feedback using this previous-instance map')
    parser.add_argument('--registration-observations',type=Path,help='Hashed static RGB observations used to initialize that map')
    parser.add_argument('--next-view-plan',type=Path,help='Execute the best scored camera request after the observed turn; explicit known-instance model feedback ablation')
    parser.add_argument('--place-regrasp',action='store_true',help='Bounded placement/regrasp contact primitive test, using recorded support corridor')
    parser.add_argument('--frozen-child',action='store_true',help=argparse.SUPPRESS)
    args,kit_args=parser.parse_known_args()
    if args.suspended_fixture and not args.static_orbit:parser.error('--suspended-fixture requires --static-orbit')
    if args.static_orbit:return static_orbit(args,kit_args)
    if args.source is None:parser.error('--source is required for trajectory replay')
    source=args.source.resolve();output=args.output.resolve()
    if args.stride<4 or args.stride%4 or args.stop_step<=args.dense_from_step:
        raise ValueError('Use a positive 4-step-aligned capture stride and a bounded held segment')
    if args.turn_start is not None and (args.turn_prior is None or not args.dense_from_step<=args.turn_start<args.stop_step):
        raise ValueError('Observed turn requires an RGB prior and start within the dense capture interval')
    if args.registration_mvs and (not args.registration_observations or args.turn_start is None):
        raise ValueError('Live registration needs static observations and an observed turn')
    next_request=None
    if args.next_view_plan:
        if not (args.registration_mvs or args.registration_depth):raise ValueError('A subsequent model-guided view requires live registration')
        plan=json.loads(args.next_view_plan.read_text())
        if plan.get('GT_read') is not False or not plan.get('feasible_requests'):raise ValueError('Need checked RGB-only view proposals')
        next_request=plan['feasible_requests'][0]
        if next_request['estimated_information_score']<=0:raise ValueError('Next view has no predicted information gain')
    if args.place_regrasp and (not args.registration_mvs or args.next_view_plan):
        raise ValueError('Place/regrasp requires live RGB registration and a separate observation task')
    if not args.frozen_child:
        import subprocess
        from preflight_runner import snapshot_source,retire_execution_copy
        output.mkdir(parents=True,exist_ok=False)
        arguments=list(sys.argv[1:])
        for flag in ('--source','--output','--turn-prior','--registration-mvs','--registration-observations','--next-view-plan','--registration-depth'):
            if flag in arguments:
                index=arguments.index(flag)+1;arguments[index]=str(Path(arguments[index]).resolve())
        frozen,command=snapshot_source(output,[sys.executable,str(ROOT/'scripts/replay_robot_capture.py'),*arguments,'--frozen-child'])
        result=subprocess.run(command,cwd=frozen,env=dict(os.environ,RECONSTRUCTION_WORKSPACE=str(WORKSPACE)))
        state_path=output/'status.json'
        state=json.loads(state_path.read_text()) if state_path.exists() else {}
        if result.returncode and state.get('state') not in ('completed','failed','stopped','interrupted'):
            state_path.write_text(json.dumps({'state':'failed','reason':'capture_child_failed',
                'child_exit_code':result.returncode,'last_periodic_status':state}))
        retire_execution_copy(output)
        return result.returncode
    rows=[json.loads(line) for line in (source/'safety.jsonl').read_text().splitlines()]
    if not rows or (args.stop_step>rows[-1]['step'] and (args.turn_start is None or args.turn_start>rows[-1]['step'])):raise ValueError('Replay prefix exceeds recorded joint trajectory')
    if args.registration_depth and (args.registration_mvs or args.turn_start is None or args.place_regrasp):raise ValueError('Depth continuation requires its own observed-turn protocol')
    output.mkdir(parents=True,exist_ok=True)
    ACTIVE_OUTPUT=output
    manifest=json.loads((source/'source_manifest.json').read_text())
    command=manifest['command']
    def option(key,default):return command[command.index(key)+1] if key in command else default
    object_name=option('--object','teddy')
    if '--asset' in command:raise ValueError('Custom asset replay needs an explicit matching scene declaration')
    actions=json.loads((source/'actions.json').read_text())
    closures=[a['step'] for a in actions if a.get('tool')=='close_gripper']
    if len(closures)!=1:raise ValueError('This bounded replay requires exactly one recorded gripper closure')
    if args.place_regrasp and args.save_start_step>closures[0]:
        raise ValueError('Place/regrasp needs RGB continuity from before closure; late initialization lost the anchor map in physical testing')
    record={'source':str(source),'API_calls':0,'new_agent_episode':False,'target_pose_written_by_controller':False,
        'sensor_depth_used':bool(args.registration_depth),'source_hashes':{f:hashlib.sha256((source/f).read_bytes()).hexdigest() for f in ['safety.jsonl','actions.json','source_manifest.json']},
        'capture_stride':args.stride,'stop_step':args.stop_step,'dense_from_step':args.dense_from_step,
        'scope':__doc__,'physics':'Fresh contact simulation; historical measured joints become interpolated motor targets. New dynamics may differ from the original episode.'}
    if args.turn_start is not None:
        record.update(physical_ablation=('Recorded grasp prefix followed by RGB-gated place/regrasp' if args.place_regrasp else 'Recorded grasp prefix followed by new locally planned observed holding turn'),
            turn_start=args.turn_start,turn_tilt_deg=args.turn_tilt,turn_prior_sha256=hashlib.sha256(args.turn_prior.read_bytes()).hexdigest())
    record['live_registration_feedback']=bool(args.registration_mvs or args.registration_depth)
    record['place_regrasp_test']=args.place_regrasp
    if next_request:record.update(next_view_request=next_request,next_view_plan_sha256=hashlib.sha256(args.next_view_plan.read_bytes()).hexdigest(),
        next_view_scope='Request scored on previous known-instance candidate mesh/RGB; path is replanned from new measured joints. No autonomous API policy.')
    (output/'protocol.json').write_text(json.dumps(record,indent=2))
    (output/'status.json').write_text(json.dumps({'state':'running','phase':'simulator_initialization','pid':os.getpid()}))
    sys.argv=[str(ROOT/'src/simulation.py'),'--robot-policy','candidate','--grasp-policy-input','legacy-geometry',
        '--headless','--enable_cameras','--no-api','--sensor-mode','rgb',
        '--object',object_name,'--output-dir',str(output),'--camera-width',option('--camera-width','1280'),
        '--camera-height',option('--camera-height','960'),'--kit_args=--/renderer/multiGpu/enabled=false',*kit_args]
    for key in ('--object-scale','--left-camera-focal-mm','--right-camera-focal-mm','--top-camera-focal-mm'):
        if key in command:sys.argv.extend([key,option(key,None)])
    if args.registration_depth:sys.argv[sys.argv.index('--sensor-mode')+1]='rgbd'
    import simulation as app
    import numpy as np
    import torch
    import imageio.v2 as imageio
    from motion.capture_readiness import RegistrationMotionGate
    from motion.dual_arm_safety import DualArmSafety
    from sensing.vision_geometry import transform
    tracker=None;registration=None;gate=RegistrationMotionGate();recovery_count=0;return_checked=False;verified_tilt=0.;verified_yaw=0.
    if args.registration_mvs:
        from sensing.perception_client import PerceptionClient
        tracker=PerceptionClient(output,'rgb','Explicit previous-instance RGB teddy map');ACTIVE_PERCEPTION=tracker
        tracker.call({'op':'initialize_known_rgb_map','source':str(source),'mvs':str(args.registration_mvs.resolve()),
            'observations':str(args.registration_observations.resolve()),'prior':str(args.turn_prior.resolve())})
    depth_seeded=False
    if args.registration_depth:
        from sensing.perception_client import PerceptionClient
        tracker=PerceptionClient(output,'rgbd','The same previously observed teddy held by the left gripper');ACTIVE_PERCEPTION=tracker
        record.update(API_calls=None,API_decision_calls=0,identity_grounding_may_call_API=True)
        (output/'protocol.json').write_text(json.dumps(record,indent=2))
    sim=app.sim_utils.SimulationContext(app.sim_utils.SimulationCfg(use_fabric=False,dt=1/120,render_interval=4,device='cpu',
        physics_material=app.sim_utils.RigidBodyMaterialCfg(static_friction=.9,dynamic_friction=.8,restitution=0.)))
    from isaacsim.core.simulation_manager import SimulationManager
    SimulationManager.enable_fabric(False)
    scene=app.InteractiveScene(app.SceneCfg(num_envs=1,env_spacing=2.,replicate_physics=True));sim.reset();scene.reset()
    robots=[scene['left_robot'],scene['right_robot']]
    entities=[];fingers=[];hands=[]
    for name,robot in zip(('left_robot','right_robot'),robots):
        entity=app.SceneEntityCfg(name,joint_names=['panda_joint.*'],body_names=['panda_hand']);entity.resolve(scene)
        entities.append(entity);fingers.append(robot.find_joints(['panda_finger_joint.*'])[0]);hands.append(entity.body_ids[0])
        robot.write_joint_state_to_sim(robot.data.default_joint_pos.clone(),torch.zeros_like(robot.data.default_joint_vel))
        robot.set_joint_position_target(robot.data.default_joint_pos.clone())
    scene.write_data_to_sim();sim.step();scene.update(1/120)
    cameras=[('top',scene['top_camera']),('wrist_left',scene['left_wrist_camera']),('wrist_right',scene['wrist_camera'])]
    cameras[0][1].set_world_poses_from_view(torch.tensor([[0.,-.02,2.20]],device=sim.device),torch.tensor([[0.,0.,.90]],device=sim.device))
    # Fail before trajectory playback if Kit did not create a rendering device.
    for _ in range(4):sim.render()
    for _,camera in cameras:
        if camera.data.output['rgb'].shape[-1]<3:raise RuntimeError('RGB renderer initialization failed')
    roots=[(r.data.root_pos_w[0].cpu().numpy(),r.data.root_quat_w[0].cpu().numpy()) for r in robots]
    safety=DualArmSafety(*roots)
    evaluation=app.SimulationEvaluation(scene['object'],output,object_name,app.args_cli.object_scale)
    steps=[r['step'] for r in rows];rgb_dir=output/'vision/rgb';rgb_dir.mkdir(parents=True,exist_ok=True)
    packets=output/'vision/packets.jsonl';states=output/'safety.jsonl';started=time.monotonic();saved=0;abort=None
    turn=None;turn_index=0;turn_stable=0;turn_finished=None;commands=None;focus_offset=None
    next_view_started=False;first_turn_finished=None;cycle_attached=True;cycle_initial_pose=None;cycle_confirmed=False;completed_stages=set()
    from motion.grasping import MotionProgress,check_place_state
    progress=MotionProgress()
    for step in range(1,args.stop_step+1):
        index=max(0,bisect.bisect_right(steps,step)-1);a=rows[index];b=rows[min(index+1,len(rows)-1)]
        fraction=float(np.clip((step-a['step'])/max(1,b['step']-a['step']),0,1))
        if step==args.turn_start:
            from motion.holding_motion import plan_reorientation
            current=[r.data.joint_pos[0,e.joint_ids].cpu().numpy().copy() for r,e in zip(robots,entities)]
            if tracker:
                valid=registration is not None and registration['registration_valid'] and step-registration['step']<=args.stride
                gate.begin(step-1,valid,current)
                if gate.mode=='failed':abort='initial_registration_missing';break
            hand=safety.ik.link_transforms(current[0],*roots[0])['panda_hand']
            reference_rotation=hand[:3,:3].copy()
            prior=np.asarray(json.loads(args.turn_prior.read_text())['hand_object_prior'])
            cloud=np.load(source/'vision/initial_visual_hull.npy')
            focus_offset=prior[:3,:3]@np.median(cloud,axis=0)+prior[:3,3]
            focus=hand[:3,3]+hand[:3,:3]@focus_offset
            k=cameras[2][1].data.intrinsic_matrices[0].cpu().numpy()
            model={'intrinsics':[float(k[0,0]),float(k[1,1]),float(k[0,2]),float(k[1,2])],
                'image_shape':tuple(cameras[2][1].data.output['rgb'].shape[1:3])}
            if args.place_regrasp:
                from motion.grasping import plan_place_regrasp
                support=next(r for r in reversed(rows) if r['step']<=closures[0])
                turn=plan_place_regrasp(safety,*current,np.asarray(support['left_joints']),np.asarray(support['right_joints']),
                    grasp_width_m=float(robots[0].data.joint_pos[0,fingers[0]].sum()))
                cycle_initial_pose=np.asarray(registration['world_object_pose'])
            else:
                from scipy.spatial.transform import Rotation
                start_tilt=float(a.get('holding_tilt_deg',0));start_yaw=float(a.get('holding_yaw_deg',0))
                initial_rotation=Rotation.from_euler('z',start_yaw,degrees=True).as_matrix()@Rotation.from_euler('y',start_tilt,degrees=True).as_matrix()
                reference=initial_rotation.T@hand[:3,:3];reference_rotation=reference
                verified_tilt=start_tilt;verified_yaw=start_yaw
                turn,_,_=plan_reorientation(safety.ik,safety,*current,reference,start_tilt,args.turn_tilt,
                    focus,focus_offset,start_yaw,start_yaw if args.turn_yaw is None else args.turn_yaw,camera=model)
            (output/'observed_turn_plan.json').write_text(json.dumps({'GT_read':False,'API_calls':0,'focus_offset_hand':focus_offset.tolist(),
                'stages':[{key:value.tolist() if isinstance(value,np.ndarray) else value for key,value in item.items()} for item in turn]},indent=2))
            commands=current
        for arm,(robot,entity) in enumerate(zip(robots,entities)):
            key='left_joints' if arm==0 else 'right_joints'
            goal=np.array(a[key])*(1-fraction)+np.array(b[key])*fraction
            if turn is not None:
                targets=np.array([turn[turn_index]['left'],turn[turn_index]['right']])
                if tracker:targets=gate.goal(targets)
                if tracker and gate.mode=='paused':commands[arm]=targets[arm].copy()
                delta=targets[arm]-commands[arm]
                commands[arm]=commands[arm]+delta*min(1.,.003/max(1e-9,float(np.max(np.abs(delta)))))
                goal=commands[arm]
            robot.set_joint_position_target(torch.tensor(goal,dtype=torch.float32,device=sim.device)[None],joint_ids=entity.joint_ids)
            opening=.04 if arm==1 or step<closures[0] else 0.
            if args.place_regrasp and turn is not None and arm==0:opening=turn[turn_index]['opening_per_finger_m']
            robot.set_joint_position_target(torch.full((1,2),opening,device=sim.device),joint_ids=fingers[arm])
        scene.write_data_to_sim();sim.step();scene.update(1/120)
        if step%4:continue
        for _,camera in cameras:camera.update(4/120)
        joints=[r.data.joint_pos[0,e.joint_ids].cpu().numpy() for r,e in zip(robots,entities)]
        clearance=safety.check(*joints,focus_offset if not args.place_regrasp or cycle_attached else None)
        if clearance['inter_arm_clearance_m']<.015 or clearance['self_clearance_m']<0:
            abort='measured_robot_clearance';break
        if args.place_regrasp and turn is not None:
            contact=check_place_state(safety,*joints)
            clearance=dict(clearance,placement_contact=contact)
            if not contact['safe']:abort='measured_placement_corridor_violation';break
        capture=step>=args.save_start_step and (step%args.stride==0 if step>=args.dense_from_step else step%48==0)
        if capture:
            from sensing.perception_client import refresh_rendered_cameras
            refresh_rendered_cameras(sim,[camera for _,camera in cameras])
            records=[]
            for name,camera in cameras:
                rgb=rgb_dir/f'{step:06d}_{name}.png';imageio.imwrite(rgb,app.rgb_np(camera.data.output['rgb'][0]))
                k=camera.data.intrinsic_matrices[0].cpu().numpy()
                records.append({'camera':name,'rgb':str(rgb),'depth_npy':None,'step':step,'timestamp_s':step/120,
                    'camera_pos_xyz':camera.data.pos_w[0].cpu().numpy().tolist(),
                    'camera_quat_wxyz':camera.data.quat_w_ros[0].cpu().numpy().tolist(),
                    'intrinsics':[float(k[0,0]),float(k[1,1]),float(k[0,2]),float(k[1,2])]})
                if args.registration_depth:
                    depth=rgb.with_suffix('.npy');np.save(depth,app.depth_np(camera.data.output['distance_to_image_plane'][0]))
                    records[-1].update(depth_npy=str(depth),sensor_mode='rgbd')
            left=robots[0];hp=transform(left.data.body_pos_w[0,hands[0]].cpu().numpy(),left.data.body_quat_w[0,hands[0]].cpu().numpy())
            grippers=[{'arm':name,'hand_pose_world':transform(robot.data.body_pos_w[0,hand].cpu().numpy(),robot.data.body_quat_w[0,hand].cpu().numpy()).tolist(),
                'finger_positions_m':robot.data.joint_pos[0,ids].cpu().numpy().astype(float).tolist()}
                for name,robot,hand,ids in zip(('left','right'),robots,hands,fingers)]
            for record in records:record.update(robot_grippers=grippers,robot_state_step=int(step))
            packet={'records':records,'hand_pose':hp.tolist(),'phase':'held' if step>=closures[0] else 'pregrasp',
                'historical_phase':a['phase'],'observed_turn_stage':turn_index if turn else None,
                'motion_goal':turn[turn_index]['stage'] if args.place_regrasp and turn else 'model_guided_view' if next_view_started else 'observed_turn',
                'map_attachment_state':('attached' if cycle_attached else 'released') if args.place_regrasp else None,
                'gripper_opening_m':float(left.data.joint_pos[0,fingers[0]].sum())}
            with packets.open('a') as f:f.write(json.dumps(packet)+'\n')
            state={'step':step,'phase':a['phase'],'left_joints':joints[0].tolist(),'right_joints':joints[1].tolist(),
                'hand_pose':hp.tolist(),'gripper_opening_m':packet['gripper_opening_m'],'dual_arm_clearance':clearance}
            with states.open('a') as f:f.write(json.dumps(state)+'\n')
            evaluation.record(step);saved+=1
            if tracker and packet['phase']=='held':
                if args.registration_depth:
                    if not depth_seeded:tracker.call({'op':'initialize_known_depth_map','model':str(args.registration_depth.resolve()),
                        'prior':str(args.turn_prior.resolve()),'hand_pose':hp.tolist()})
                    result=tracker.call(dict(packet,op='observe',ground=not depth_seeded,initialize=False,allow_grounding=not depth_seeded))
                    depth_seeded=True
                    registration=dict(result,step=step,world_object_pose=result['estimated_object_pose'],
                        audit={'method':'live_RGBD_instance_registration','depth':result.get('measured_depth_registration')})
                    with (output/'perception.jsonl').open('a') as stream:
                        stream.write(json.dumps({'step':step,**{k:v for k,v in result.items() if k!='records'}})+'\n')
                    with (output/'registered_observations.jsonl').open('a') as stream:
                        for row in result.get('records',[]):stream.write(json.dumps(row)+'\n')
                else:
                    registration=tracker.call({'op':'register_known_rgb_map',
                        **({'records':records} if args.place_regrasp else {'record':next(r for r in records if r['camera']=='wrist_right')}),
                        'hand_pose':hp.tolist()})
                if turn is not None:
                    before=gate.mode;gate.observe(step,registration['registration_valid'],joints)
                    if before!=gate.mode:
                        event={'step':step,'from':before,'to':gate.mode,'audit':registration['audit'],'API_calls':0}
                        with (output/'recovery_events.jsonl').open('a') as stream:stream.write(json.dumps(event)+'\n')
        if turn is not None:
            targets=np.array([turn[turn_index]['left'],turn[turn_index]['right']])
            if tracker:
                if gate.expired(step) or gate.mode=='failed':abort='registration_recovery_exhausted';break
                if gate.mode=='returning' and not return_checked:
                    if args.place_regrasp:
                        from motion.grasping import check_place_path
                        collision=check_place_path(safety,*joints,*gate.last_good)
                    else:collision=safety.path(*joints,*gate.last_good,focus_offset)
                    with (output/'recovery_events.jsonl').open('a') as stream:
                        stream.write(json.dumps({'step':step,'tool':'check_return_path','check':collision})+'\n')
                    if not collision['safe']:abort='registration_return_path_unsafe';break
                    return_checked=True
                if gate.mode=='recovered':
                    if args.place_regrasp:
                        recovery_count+=1
                        if recovery_count>2:abort='registration_recovery_attempt_limit';break
                        gate.begin(step,True,joints);commands=[q.copy() for q in joints]
                        turn_stable=0;return_checked=False
                        with (output/'recovery_events.jsonl').open('a') as stream:
                            stream.write(json.dumps({'step':step,'tool':'resume_same_contact_stage',
                                'stage':turn[turn_index]['stage'],'recovery_attempt':recovery_count})+'\n')
                        continue
                    recovery_count+=1
                    if recovery_count>2:abort='registration_recovery_attempt_limit';break
                    from motion.holding_motion import plan_overlap_baseline
                    hand=safety.ik.link_transforms(joints[0],*roots[0])['panda_hand'];focus=hand[:3,3]+hand[:3,:3]@focus_offset
                    if next_view_started:
                        from motion.holding_motion import plan_registered_observation
                        overlap=plan_registered_observation(safety,*joints,focus,focus_offset,model,next_request);extra=overlap[-1]
                    else:
                        overlap=plan_overlap_baseline(safety.ik,safety,*joints,focus,focus_offset,model);extra=overlap[-1]
                    # Replan from the recovered measured state; the inserted
                    # overlap step holds the object while adding stereo baseline.
                    rest=[]
                    if not next_view_started:
                        rest,_,_=plan_reorientation(safety.ik,safety,extra['left'],extra['right'],reference_rotation,
                            verified_tilt,args.turn_tilt,focus,focus_offset,verified_yaw,verified_yaw if args.turn_yaw is None else args.turn_yaw,camera=model)
                    for stage in overlap:stage.update(holding_tilt_deg=verified_tilt,holding_yaw_deg=verified_yaw)
                    turn=overlap+rest;turn_index=0;turn_stable=0;return_checked=False
                    gate.begin(step,True,joints);commands=[j.copy() for j in joints]
                    with (output/'recovery_events.jsonl').open('a') as stream:
                        stream.write(json.dumps({'step':step,'tool':'replan_model_guided_view' if next_view_started else 'replan_with_overlap_baseline','baseline_m':extra.get('requested_baseline_m'),
                            'remaining_stages':len(turn),'recovery_attempt':recovery_count,
                            'stages':[{k:v.tolist() if isinstance(v,np.ndarray) else v for k,v in stage.items()} for stage in turn]})+'\n')
                    targets=np.array([turn[0]['left'],turn[0]['right']])
                targets=gate.goal(targets)
            error=float(np.max(np.abs(np.array(joints)-targets)))
            if args.place_regrasp and progress.stalled(turn_index,step,error,not tracker or gate.mode=='moving'):
                abort='measured_place_regrasp_stage_stalled';break
            optical_ready=True
            if (not tracker or gate.mode=='moving') and 'camera_eye_goal' in turn[turn_index]:
                optical_ready=np.linalg.norm(cameras[2][1].data.pos_w[0].cpu().numpy()-turn[turn_index]['camera_eye_goal'])<.005
            turn_stable=turn_stable+4 if error<.018 and optical_ready else 0
            if tracker and gate.mode=='returning' and turn_stable>=24:
                gate.returned(step);turn_stable=0
                with (output/'recovery_events.jsonl').open('a') as stream:
                    stream.write(json.dumps({'step':step,'from':'returning','to':'verify'})+'\n')
            verified=not tracker or (gate.mode=='moving' and registration is not None and registration['step']==step and registration['registration_valid'])
            required_dwell=turn[turn_index].get('dwell_steps',24)
            if turn_stable>=required_dwell and verified:
                stage=turn[turn_index]
                if args.place_regrasp and turn_index not in completed_stages:
                    pose=np.asarray(registration['world_object_pose'])
                    if stage.get('require_table_support'):
                        bottom=float(np.min((cloud@pose[:3,:3].T+pose[:3,3])[:,2]));cycle_initial_pose=pose.copy()
                        if abs(bottom-.75)>.008:abort='RGB_placement_support_not_confirmed';break
                    if stage.get('detach_after') or stage.get('attach_after'):
                        attached=bool(stage.get('attach_after'));opening=packet['gripper_opening_m']
                        if (attached and not .003<opening<.079) or (not attached and opening<.075):
                            abort='regrasp_finger_state_failed';break
                        tracker.call({'op':'set_known_map_attachment','step':step,'hand_pose':hp.tolist(),'attached':attached});cycle_attached=attached
                    if stage.get('verify_lift'):
                        # Original static-map origin is the visual table pose.
                        lift=float(pose[2,3]-cycle_initial_pose[2,3])
                        cycle_confirmed=bool(lift>.055 and .003<packet['gripper_opening_m']<.079)
                        if not cycle_confirmed:abort='RGB_regrasp_lift_not_confirmed';break
                    completed_stages.add(turn_index)
                    with (output/'recovery_events.jsonl').open('a') as stream:
                        stream.write(json.dumps({'step':step,'tool':'place_regrasp_stage_completed','stage':stage['stage'],
                            'registered':True,'gripper_opening_m':packet['gripper_opening_m'],'API_calls':0})+'\n')
                if tracker:gate.checkpoint(joints);return_checked=False
                verified_tilt=turn[turn_index].get('holding_tilt_deg',verified_tilt);verified_yaw=turn[turn_index].get('holding_yaw_deg',verified_yaw)
                if turn_index<len(turn)-1:turn_index+=1;turn_stable=0
                elif turn_stable>=48 and turn_finished is None:turn_finished=step
        if turn_finished is not None and step>=turn_finished+48:
            if next_request and not next_view_started:
                from motion.holding_motion import plan_registered_observation
                if not verified:continue
                hand=safety.ik.link_transforms(joints[0],*roots[0])['panda_hand'];focus=hand[:3,3]+hand[:3,:3]@focus_offset
                turn=plan_registered_observation(safety,*joints,focus,focus_offset,model,next_request)
                first_turn_finished=turn_finished;next_view_started=True;turn_finished=None
                turn_index=0;turn_stable=0;return_checked=False;commands=[q.copy() for q in joints];gate.begin(step,True,joints)
                with (output/'recovery_events.jsonl').open('a') as stream:
                    stream.write(json.dumps({'step':step,'tool':'start_model_guided_view','request':next_request,
                        'stages':[{k:v.tolist() if isinstance(v,np.ndarray) else v for k,v in stage.items()} for stage in turn],
                        'API_calls':0,'GT_read':False})+'\n')
            else:break
        if step%240==0:
            status={'state':'running','phase':'physical_joint_replay','step':step,'saved_packets':saved,'elapsed_s':time.monotonic()-started}
            (output/'status.json').write_text(json.dumps(status));print(json.dumps(status),flush=True)
    if args.turn_start is not None and turn_finished is None and abort is None:abort='observed_turn_timeout'
    status={'state':'failed' if abort else 'completed','reason':abort,'last_step':step,'saved_packets':saved,'elapsed_s':time.monotonic()-started,
        'observed_turn_completed':first_turn_finished is not None or turn_finished is not None,
        'model_guided_view_completed':bool(next_view_started and turn_finished is not None),
        'live_registration_feedback':bool(tracker),'recovery_attempts':recovery_count,'final_registration_state':gate.mode,
        'autonomous_agent_success':False,'grasp_success':None,'quality_pass':False,
        'place_regrasp_completed':cycle_confirmed if args.place_regrasp else None}
    (output/'status.json').write_text(json.dumps(status,indent=2));print(json.dumps(status),flush=True)
    if tracker:tracker.close();ACTIVE_PERCEPTION=None
    write_capture_video(output)
    # Kit teardown sometimes blocks after all artifacts have flushed.
    import threading
    timer=threading.Timer(15,lambda:os._exit(2 if abort else 0));timer.daemon=True;timer.start()
    app.simulation_app.close(wait_for_replicator=False,skip_cleanup=True)
    return 2 if abort else 0


if __name__=='__main__':
    try:raise SystemExit(main())
    except Exception as exc:
        import traceback
        traceback.print_exc()
        if ACTIVE_PERCEPTION is not None:
            try:ACTIVE_PERCEPTION.close()
            except Exception:pass
        if ACTIVE_OUTPUT is not None:
            (ACTIVE_OUTPUT/'status.json').write_text(json.dumps({'state':'failed','error_type':type(exc).__name__,
                'new_agent_episode':False,'quality_pass':False},indent=2))
        sys.stdout.flush();sys.stderr.flush();os._exit(2)
