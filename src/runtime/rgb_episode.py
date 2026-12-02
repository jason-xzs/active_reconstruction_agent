"""RGB robot control with optional agent-selected raw depth, never object pose.

SimulationEvaluation is a write-only recorder for later audit, not policy feedback.
Reconstruction handoff remains explicit; a Codex held judgment is not asset acceptance.
"""
import json
import numpy as np
import torch
import imageio.v2 as imageio
from scipy.spatial.transform import Rotation
from isaaclab.managers import SceneEntityCfg
from motion.dual_arm_safety import DualArmSafety
from motion.wrist_camera import matrix_from_wxyz
from harness.rgb_control import robot_state
from motion.joint_execution import next_joint_target, command_path_rejection


def run_rgb_episode(sim, scene, agent, args, out, evaluation):
    robots=[scene['left_robot'],scene['right_robot']]
    entities=[]; fingers=[]
    for name, robot in zip(('left_robot','right_robot'),robots):
        entity=SceneEntityCfg(name,joint_names=['panda_joint.*'],body_names=['panda_hand'])
        entity.resolve(scene);entities.append(entity)
        fingers.append(robot.find_joints(['panda_finger_joint.*'])[0])
        robot.write_joint_state_to_sim(robot.data.default_joint_pos.clone(),torch.zeros_like(robot.data.default_joint_vel))
        robot.set_joint_position_target(robot.data.default_joint_pos.clone())
    roots=[(r.data.root_pos_w[0].cpu().numpy(),r.data.root_quat_w[0].cpu().numpy()) for r in robots]
    safety=DualArmSafety(*roots)
    camera_map={'top':scene['top_camera'],'wrist_left':scene['left_wrist_camera'],'wrist_right':scene['wrist_camera']}
    camera_names=['top','wrist_left'];cameras=list(camera_map.values())
    full=args.task=='full';stage='tabletop' if full else 'grasp';capture_serial=0
    commands=[r.data.default_joint_pos[:,e.joint_ids].clone() for r,e in zip(robots,entities)]
    openings=[.08,.08];step=0;feedback=None;actions=[];claimed_held=False;stop='decision_limit'
    fixture=None
    if getattr(args,'acquisition_fixture',None):
        if not full or args.acquisition_space!='rotation-grid':raise ValueError('Fixture only supports declared acquisition ablation')
        from runtime.acquisition_fixture import initialize_fixture
        fixture,commands,openings=initialize_fixture(args.acquisition_fixture,scene,robots,entities,fingers,args.object,out)
        stage='held_inspection';claimed_held=True  # Inherited prefix judgment, explicitly labeled in metadata below.
    previous_images=[];depth_queries=[];use_depth=args.grasp_policy_input=='uncalibrated';identity_reference=None
    failed_grasp_attempts=0
    grasp_reference=None
    planner=None
    if getattr(args,'acquisition_space','free')=='rotation-grid':
        from policy.unknown_rotation_grid import RotationGrid
        planner=RotationGrid(args.view_policy)
        agent.acquisition_provider=planner.packet
        def record_grid_capture(records):
            planner.capture(records,state(),stage)
            (out/'acquisition_protocol.json').write_text(json.dumps(planner.packet(),indent=2))
        agent.acquisition_capture=record_grid_capture
    (out/'agent_images').mkdir(exist_ok=True)
    (out/'sensor_views').mkdir(exist_ok=True)
    writer=imageio.get_writer(out/'rollout.mp4',fps=12,macro_block_size=1)

    def joint_values():
        return [r.data.joint_pos[0,e.joint_ids].cpu().numpy().copy() for r,e in zip(robots,entities)]

    def hand_pose(index):
        r=robots[index];e=entities[index];p=r.data.body_pos_w[0,e.body_ids[0]].cpu().numpy()
        q=r.data.body_quat_w[0,e.body_ids[0]].cpu().numpy();t=np.eye(4)
        t[:3,:3]=matrix_from_wxyz(q);t[:3,3]=p
        return t

    def state():
        q=joint_values()
        packet=dict(physics_step=step,timestamp_s=step*sim.get_physics_dt(),
            left_joints_rad=q[0].tolist(),right_joints_rad=q[1].tolist(),
            left_hand_pose_world=hand_pose(0).tolist(),right_hand_pose_world=hand_pose(1).tolist(),
            left_gripper_opening_m=float(robots[0].data.joint_pos[0,fingers[0]].sum()),
            right_gripper_opening_m=float(robots[1].data.joint_pos[0,fingers[1]].sum()),
            last_action_feedback=feedback)
        for i,name in enumerate(('left','right')):
            packet[name+'_joint_targets_rad']=commands[i][0].cpu().tolist()
            packet[name+'_joint_velocities_rad_s']=robots[i].data.joint_vel[0,entities[i].joint_ids].cpu().tolist()
            packet[name+'_finger_velocities_m_s']=robots[i].data.joint_vel[0,fingers[i]].cpu().tolist()
            packet[name+'_gripper_command_m']=openings[i]
        return robot_state(packet)

    def rgb(camera):
        a=camera.data.output['rgb'][0].cpu().numpy()[...,:3]
        return a.astype(np.uint8)

    def safe(check):
        # Conservative finger spheres extend below real finger tips at contact.
        # Fixed hand workspace also protects the real 112 mm finger envelope.
        return (check['inter_arm_clearance_m']>=.025 and
                check['self_clearance_m']>=0 and check['table_clearance_m']>=-.015)

    def advance(count,goal=None,index=None):
        nonlocal step
        for _ in range(count):
            if step>=args.max_steps:raise RuntimeError('physics_step_limit')
            if goal is not None:
                destination=torch.as_tensor(goal,device=sim.device,dtype=commands[index].dtype).reshape(1,7)
                commands[index]=next_joint_target(commands[index],destination,args.max_joint_step)
            measured=joint_values();actual=safety.check(*measured)
            target=safety.check(*[q[0].cpu().numpy() for q in commands])
            if not safe(actual) or not safe(target):
                error=RuntimeError('robot_clearance_stop')
                error.clearance_diagnostic=dict(physics_step=step,task_stage=stage,
                    actual_check=actual,command_check=target,
                    actual_joints=[q.tolist() for q in measured],
                    commanded_joints=[q[0].cpu().tolist() for q in commands])
                raise error
            for i,(r,e) in enumerate(zip(robots,entities)):
                r.set_joint_position_target(commands[i],joint_ids=e.joint_ids)
                r.set_joint_position_target(torch.tensor([[openings[i]/2]*2],device=sim.device),joint_ids=fingers[i])
            cameras[0].set_world_poses_from_view(torch.tensor([[0.,-.02,2.20]],device=sim.device),
                                               torch.tensor([[0.,0.,.90]],device=sim.device))
            scene.write_data_to_sim();sim.step();scene.update(sim.get_physics_dt());step+=1
            if step%8==0:
                for c in cameras:c.update(sim.get_physics_dt()*8)
                writer.append_data(np.concatenate([rgb(c) for c in cameras],axis=1))
                evaluation.record(step)

    agent.state_provider=state
    def inspect_depth(camera,pixel):
        if not use_depth or camera not in camera_names:raise ValueError('Unavailable depth stream')
        xy=np.asarray(pixel,dtype=float)
        if xy.shape!=(2,) or not np.isfinite(xy).all() or (xy<0).any() or (xy>1000).any():
            raise ValueError('Choose a pixel in the full RGB image, coordinates 0..1000')
        c=camera_map[camera]
        depth=np.squeeze(c.data.output['distance_to_image_plane'][0].cpu().numpy())
        h,w=depth.shape;x,y=np.clip(np.rint(xy/1000*[w-1,h-1]).astype(int),[0,0],[w-1,h-1])
        patch=depth[max(0,y-1):y+2,max(0,x-1):x+2];valid=patch[np.isfinite(patch)&(patch>0)&(patch<4)]
        result=dict(physics_step=step,camera=camera,pixel_xy_1000=xy.tolist(),
            camera_z_depth_m=float(depth[y,x]) if np.isfinite(depth[y,x]) and 0<depth[y,x]<4 else None,
            patch_range_m=[float(valid.min()),float(valid.max())] if len(valid) else None,
            source='raw sensor camera-Z depth; no extrinsic transform or target mask')
        depth_queries.append(result);return result
    agent.depth_provider=inspect_depth
    def grasp_evidence():
        if stage!='grasp' or grasp_reference is None:raise ValueError('Close the gripper in the grasp phase before requesting grasp evidence')
        from harness.codex_agent import image_data
        paths=list(grasp_reference['images'])
        for name in ('top','wrist_left'):
            path=out/'agent_images'/f'grasp_review_{step:06d}_{name}.png';imageio.imwrite(path,rgb(camera_map[name]));paths.append(path)
        return dict(before_closure_robot_state=grasp_reference['state'],current_robot_state=state(),
            image_order=['before closure top','before closure left wrist','current top','current left wrist'],
            instruction='Judge the same task object across these images, not the camera housings. A target that stays on the table or merely disappears behind fingers is not confirmed held. If uncertain, change view or reattempt; do not infer success from a closed gripper.',
            _images=[image_data(path) for path in paths])
    agent.grasp_evidence_provider=grasp_evidence
    def capture(views,start_id):
        nonlocal capture_serial
        capture_serial+=1;rows=[]
        for offset,prompt in enumerate(views):
            name=prompt['camera']
            if name not in ('top','wrist_right'):raise ValueError('Reconstruction uses only top/right')
            if any(r['rgb'].endswith(f'_{step:06d}_{name}.png') for r in workspace.records):
                raise ValueError('Same camera and physical state already captured; choose a new view')
            camera=camera_map[name];prefix=out/'sensor_views'/f'{capture_serial:03d}_{step:06d}_{name}'
            imageio.imwrite(prefix.with_suffix('.png'),rgb(camera))
            depth=np.squeeze(camera.data.output['distance_to_image_plane'][0].cpu().numpy())
            np.save(str(prefix)+'_depth.npy',depth)
            k=camera.data.intrinsic_matrices[0].cpu().numpy()
            rows.append(dict(id=start_id+offset,rgb=str(prefix.with_suffix('.png')),
                depth_npy=str(prefix)+'_depth.npy',mask_npy=str(prefix)+'_mask.npy',
                intrinsics=[float(k[0,0]),float(k[1,1]),float(k[0,2]),float(k[1,2])],
                intrinsics_source='factory_sensor_metadata',source_camera=name,camera_purpose='reconstruction',prompt=prompt))
            evaluation.capture_camera(start_id+offset,step,name,camera,capture_key=str(prefix.with_suffix('.png')))
            # Separate robot-only sidecar. No camera transform or target pose is
            # ever copied from the write-only evaluator into reconstruction.
            with (out/'sensor_views/capture_proprioception.jsonl').open('a') as stream:
                stream.write(json.dumps(dict(rgb=str(prefix.with_suffix('.png')),physics_step=step,
                    task_stage=stage,robot_state=state(),source='robot_proprioception',camera_extrinsics='unknown'))+'\n')
        return rows
    workspace=None
    if full:
        from harness.uncalibrated_workspace import UncalibratedWorkspace
        workspace=UncalibratedWorkspace(out,capture,limit=min(12,args.explore_views*2),max_versions=agent.max_asset_versions)
        agent.uncalibrated_workspace=workspace
    observation=dict(phase='rgb_control',task='Pick up the object with the left gripper; inspect and correct from RGB feedback.',
        target_description={'cube':'the small six-colour textured cube initially on the table',
            'teddy':'the small beige stuffed teddy bear initially on the table','doll':'the toy doll initially on the table'}.get(args.object,'the movable task object initially on the table'),
        robot_hardware='The dark blue/grey boxes attached beside the robot grippers are camera housings, not the movable task object.',
        robot='dual Franka Panda',coordinate_frame='shared robot world frame, metres; quaternion wxyz',
        table_height_m=.75,workspace_m={'left':[[-.48,.30],[-.4,.4],[.865,1.48]],
                                      'right':[[-.30,.48],[-.4,.4],[.88,1.48]]},
        maximum_translation_m=.16,hand_geometry={'finger_contact_local_z_m':.105,'finger_tip_local_z_m':.112},
        input_contract='UNKNOWN_EXTRINSICS_AGENT_SELECTED_DEPTH' if use_depth else 'RGB_PROPRIO_ONLY_NO_CAMERA_CALIBRATION_NO_OBJECT_GEOMETRY',
        depth_inspection_available=use_depth)
    from motion.held_path import LIMITS,held_path_diagnostic
    observation['held_motion_path_limits']=dict(LIMITS,applies_to='left arm during held inspection; robot kinematics only')
    try:
        advance(120)
        if fixture:
            from runtime.acquisition_fixture import install_seed_observations
            seeded=install_seed_observations(fixture,workspace,out,evaluation)
            # Sidecar records robot state only. The copied images are genuine
            # shared prefix observations, not new captures in this continuation.
            with (out/'sensor_views/capture_proprioception.jsonl').open('a') as stream:
                for row in seeded:stream.write(json.dumps(dict(rgb=row['rgb'],physics_step=step,task_stage=stage,robot_state=state(),source='shared_prefix_seed_at_initialization',camera_extrinsics='unknown'))+'\n')
            planner.capture(seeded,state(),stage)
            (out/'acquisition_protocol.json').write_text(json.dumps(planner.packet(),indent=2))
            (out/'evaluation/fixture_initial_robot_state.json').write_text(json.dumps(state(),indent=2))
        observation['home_hand_poses_world']={name:hand_pose(i).tolist() for i,name in enumerate(('left','right'))}
        for turn in range(agent.max_turns):
            purpose='manipulation' if stage=='grasp' else 'reconstruction'
            camera_names=['top','wrist_left'] if stage=='grasp' else ['top','wrist_right']
            images=[]
            for name in camera_names:
                c=camera_map[name]
                path=out/'agent_images'/f'{step:06d}_{name}.png';imageio.imwrite(path,rgb(c));images.append(path)
                # Preserve actually observed sensor evidence for offline review,
                # without putting any extrinsics into the policy or manifest.
                if use_depth:
                    depth_path=path.with_name(path.stem+'_depth.npy')
                    np.save(depth_path,np.squeeze(c.data.output['distance_to_image_plane'][0].cpu().numpy()))
                    k=c.data.intrinsic_matrices[0].cpu().numpy()
                    record=dict(rgb=str(path),depth_npy=str(depth_path),source_camera=name,
                        intrinsics=[float(k[0,0]),float(k[1,1]),float(k[0,2]),float(k[1,2])],
                        intrinsics_source='factory_sensor_metadata',camera_purpose=purpose,task_stage=stage,
                        physics_step=step,camera_extrinsics='unknown',selected_for_reconstruction=False)
                    with (out/'agent_images/sensor_index.jsonl').open('a') as stream:stream.write(json.dumps(record)+'\n')
            if identity_reference is None:identity_reference=images[0]
            from harness.rgb_control import identity_reference_context
            model_images,order=identity_reference_context(identity_reference,previous_images,images,camera_names)
            observation.update(last_action_feedback=feedback,remaining_decisions=agent.max_turns-turn,image_order=order,
                grasp_evidence_reviewed=False,
                camera_purpose=purpose,task_stage=stage,
                grasp_attempts_remaining=max(0,args.max_grasp_attempts-failed_grasp_attempts),
                task=('Acquisition-only continuation from a previously executed Codex grasp. Two real source captures are shared initial observations. Inspect current holding visually and choose listed rotations; report incomplete if holding is lost. No new grasp is being claimed.' if fixture else
                      'Grasp, expose previously hidden surfaces, reconstruct, inspect and correct the asset' if full else observation['task']),
                recent_actions=[dict(action=r['action'],feedback={k:v for k,v in r.get('feedback',{}).items() if k!='action'})
                    for r in actions if r.get('purpose')==purpose][-2:])
            if stage=='grasp':
                from harness.grasp_retry_context import grasp_retry_history
                observation['grasp_retry_history']=grasp_retry_history(actions)
            else:observation.pop('grasp_retry_history',None)
            if workspace:observation.update(capture_count=len(workspace.records),capture_limit=workspace.limit,asset_status=workspace.status())
            if planner:observation['acquisition_protocol']=planner.packet()
            action=agent.act(observation,model_images);previous_images=images;before=state()
            if action['tool']=='begin_grasp':
                stage='grasp';previous_images=[];feedback={'phase_changed':'grasp','motion_executed':False}
                actions.append(dict(step=step,action=action,before=before,purpose=purpose));continue
            if action['tool']=='finish_grasp':
                claimed_held=action['held']
                actions.append(dict(step=step,action=action,before=before,purpose=purpose))
                if full and claimed_held:
                    stage='held_inspection';previous_images=[];feedback={'phase_changed':stage,'agent_held_judgment':True};continue
                if not claimed_held:
                    failed_grasp_attempts+=1
                    if failed_grasp_attempts<args.max_grasp_attempts:
                        feedback=dict(grasp_attempt_failed=True,retry_required=True,
                            attempts_remaining=args.max_grasp_attempts-failed_grasp_attempts,
                            previous_judgment=action['reason'],motion_executed=False,
                            instruction='Reobserve and choose a changed recovery yourself. No automatic motion or reset occurred.')
                        agent.memory.record('grasp_attempt_failed',feedback)
                        continue
                stop='codex_grasp_handoff' if claimed_held else 'codex_reported_incomplete';break
            if action['tool']=='finish_episode':
                stop='agent_reported_incomplete' if action.get('incomplete') else 'codex_workflow_finished'
                actions.append(dict(step=step,action=action,before=before,purpose=purpose));break
            feedback={'action':action,'executed':False};path_rejections=[]
            try:
                if action['tool']=='move_arm':
                    index=('left','right').index(action['arm']);pose=hand_pose(index)
                    position=np.array(action['position_xyz']);rotation=matrix_from_wxyz(action['quaternion_wxyz'])
                    if (np.linalg.norm(position-pose[:3,3])<.001 and
                            np.degrees(Rotation.from_matrix(rotation@pose[:3,:3].T).magnitude())<1):
                        raise ValueError('Requested pose is already reached; choose a changed view/action or inspect existing evidence')
                    if np.linalg.norm(position-pose[:3,3])>.160001:raise ValueError('translation_exceeds_0.16_m; choose an intermediate pose')
                    q=joint_values()
                    def checked_path(candidate):
                        if stage=='held_inspection' and index==0 and not held_path_diagnostic(safety.ik,q[index],candidate)['allowed']:
                            return False
                        samples=max(40,int(np.ceil(np.max(abs(candidate-q[index]))/.02))+1)
                        for alpha in np.linspace(0,1,samples):
                            trial=[x.copy() for x in q];trial[index]=q[index]*(1-alpha)+candidate*alpha
                            check=safety.check(*trial)
                            if not safe(check):
                                from motion.path_rejection_feedback import explain
                                path_rejections.append(explain(check,alpha,action['arm']))
                                return False
                        rejected=command_path_rejection(safety.check,safe,
                            [v[0].cpu().numpy() for v in commands],index,candidate,args.max_joint_step)
                        if rejected:
                            from motion.path_rejection_feedback import explain
                            detail=explain(rejected['check'],
                                rejected['command_step']/max(1,rejected['planned_command_steps']),action['arm'])
                            detail.update(path_scope='actual_discrete_joint_commands',
                                command_step=rejected['command_step'])
                            path_rejections.append(detail)
                            return False
                        return True
                    goal=safety.ik.solve_hand(q[index],position,rotation,*roots[index],accept_solution=checked_path)
                    from motion.joint_execution import joint_motion_steps
                    required=joint_motion_steps(commands[index][0].cpu().tolist(),goal.tolist(),args.max_joint_step)
                    if required>args.max_steps-step:raise ValueError('Insufficient remaining physics steps for the complete checked motion')
                    advance(required,goal,index)
                    actual=hand_pose(index);err=float(np.linalg.norm(actual[:3,3]-position))
                    angle=float(np.degrees(Rotation.from_matrix(rotation@actual[:3,:3].T).magnitude()))
                    joint_error=float(np.max(abs(joint_values()[index]-goal)))
                    feedback.update(executed=True,position_error_m=err,orientation_error_deg=angle,
                                    reached=err<.012 and angle<5,joint_goal_error_rad=joint_error,
                                    executed_physics_steps=required)
                    if stage=='held_inspection' and index==0:
                        feedback['held_path_check']=held_path_diagnostic(safety.ik,q[index],goal)
                    if not feedback['reached']:
                        # Hold actual joints instead of retaining an unreachable
                        # target while the model reasons about its next action.
                        commands[index]=robots[index].data.joint_pos[:,entities[index].joint_ids].clone()
                        feedback['unreached_target_cancelled']=True
                elif action['tool']=='set_gripper':
                    index=('left','right').index(action['arm'])
                    if stage=='grasp' and index==0 and action['opening_m']<openings[0]-.01:
                        paths=[]
                        for name in ('top','wrist_left'):
                            path=out/'agent_images'/f'preclosure_{step:06d}_{name}.png';imageio.imwrite(path,rgb(camera_map[name]));paths.append(path)
                        grasp_reference=dict(images=paths,state=state())
                    openings[index]=action['opening_m'];advance(96)
                    feedback.update(executed=True,grasp_verified=False)
                else:raise ValueError('Action outside RGB control contract')
            except ValueError as exc:
                feedback.update(rejection=str(exc))
                if path_rejections:
                    feedback['robot_path_rejections']=path_rejections[:3]
            if planner:
                planner.record_attempt(action,feedback)
                (out/'acquisition_protocol.json').write_text(json.dumps(planner.packet(),indent=2))
            actions.append(dict(step=step,action=action,before=before,after=state(),feedback=feedback,purpose=purpose))
            (out/'actions.json').write_text(json.dumps(actions,indent=2))
    except Exception as exc:
        stop=getattr(exc,'stop_reason',None) or type(exc).__name__;feedback={'reason':stop,'error_type':type(exc).__name__}
        feedback['detail']=str(exc)[:400]
        if hasattr(exc,'clearance_diagnostic'):feedback['clearance_diagnostic']=exc.clearance_diagnostic
    finally:
        writer.close()
    from runtime.episode_outcome import control_outcome
    missing_cameras=workspace.status()['missing_required_camera_measurements'] if workspace else []
    camera_contract_met=bool(workspace and not missing_cameras)
    outcome=control_outcome(full=full,stop=stop,claimed_held=claimed_held,
        asset_available=bool(workspace and workspace.latest),missing_cameras=missing_cameras)
    metadata=dict(episode_status=outcome['episode_status'],
        input_contract=observation['input_contract'],grasp_cameras=['top','wrist_left'],reconstruction_cameras=['top','wrist_right'],
        perception_worker_started=False,target_depth_read=bool(depth_queries),depth_query_count=len(depth_queries),camera_calibration_supplied=False,
        object_pose_read_for_control=False,agent_held_judgment=claimed_held,
        independent_grasp_acceptance=None,reconstruction_completed=bool(workspace and workspace.latest),
        workflow_completed=outcome['workflow_completed'],tool_workflow_completed=outcome['tool_workflow_completed'],
        reconstruction_camera_contract_met=camera_contract_met,
        missing_required_camera_measurements=missing_cameras,
        captured_sensor_views=workspace.status()['captured_sensor_views'] if workspace else {},
        corrective_rounds=workspace.corrective_rounds if workspace else 0,
        correction_cycle_completed=bool(outcome['workflow_completed'] and workspace.corrective_rounds>0),
        capture_count=len(workspace.records) if workspace else 0,full_asset_accepted=None,acceptance_status='not_assessed',
        quality_status=workspace.status().get('quality_status','not_independently_assessed') if workspace else 'not_assessed',
        stop_reason=stop,agent_calls=agent.calls,physics_steps=step,
        failed_grasp_attempts=failed_grasp_attempts,
        scope='Unknown-extrinsic agent-selected actions and RGB-D acquisition. Workflow completion is not independent asset quality acceptance.')
    (out/'metadata.json').write_text(json.dumps(metadata,indent=2))
    if fixture:
        metadata.update(artifact_role='acquisition_only_continuation',new_grasp_executed=False,agent_held_judgment=None,
            held_judgment_source='inherited previously executed and independently verified Codex prefix',
            seed_capture_count=2,new_capture_count=max(0,len(workspace.records)-2),
            scope='Matched post-grasp acquisition-only ablation. Simulator initialization uses a recorded object state, never supplied to online policy or reconstruction. Not a new full grasp episode.')
        (out/'metadata.json').write_text(json.dumps(metadata,indent=2))
    (out/'depth_queries.json').write_text(json.dumps(depth_queries,indent=2))
    (out/'actions.json').write_text(json.dumps(actions,indent=2))
    if outcome['exit_code']:(out/'failure.json').write_text(json.dumps({'reason':outcome['failure_reason'],
        'missing_required_camera_measurements':missing_cameras,'feedback':feedback},indent=2))
    agent.memory.record('control_episode_outcome',dict(stop_reason=stop,
        agent_held_judgment=claimed_held,feedback=feedback,reconstruction_completed=metadata['reconstruction_completed']))
    agent.close()
    print('[RGB control]',stop,'actions',len(actions),flush=True)
    return outcome['exit_code']
