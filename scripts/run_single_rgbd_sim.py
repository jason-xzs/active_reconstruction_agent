"""Strict single-camera physical acquisition with measured or model policy.

Reuses the project's Isaac scene/assets/IK; creates only the selected RGB-D.
Model calls require --agent-model. No target-geometry input to the policy.
Failures remain failures; no attachment assist.
"""
import argparse
import json
import sys
import time
import os
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT/'src'), str(ROOT/'scripts')]
p = argparse.ArgumentParser(description=__doc__)
p.add_argument('--setup', choices=('fixed_top', 'moving_observer'), required=True)
p.add_argument('--object', default='teddy', choices=('cube', 'teddy', 'doll'))
p.add_argument('--asset', type=Path)
p.add_argument('--initial-offset-xy',type=float,nargs=2,default=(0.,0.),metavar=('X','Y'),help='Evaluation setup only: predeclared object placement offset in metres, at most 30 mm per axis')
p.add_argument('--initial-yaw-deg',type=float,default=0.,help='Evaluation setup only: initial object yaw, never used as a policy pose estimate')
p.add_argument('--output', type=Path, required=True)
p.add_argument('--frozen-child', action='store_true', help=argparse.SUPPRESS)
p.add_argument('--views', type=int, default=6)
p.add_argument('--max-steps', type=int, default=6500)
p.add_argument('--width', type=int, default=640)
p.add_argument('--height', type=int, default=480)
p.add_argument('--render-device',default='cuda:0',help='Isaac rendering device; rigid-body physics remains on CPU')
p.add_argument('--top-height', type=float, default=1.55)
p.add_argument('--grasp-approach',choices=('vertical','oblique'),default='vertical',help='Measured contact approach; oblique is a fixed-top development alternative')
p.add_argument('--agent-model', help='Explicit paid candidate-action Agent; no local action fallback')
p.add_argument('--reconstruction-model', help='Code-reconstruction backbone independent of the action policy; defaults to --agent-model when code reconstruction is enabled')
p.add_argument('--fixed-grasp',action='store_true',help='Use the same measured local grasp as non-Agent policies; isolate view selection')
p.add_argument('--reconstruct-code', action='store_true', help='Causal Blender code updates after verified grasp and new observations')
p.add_argument('--experimental-local-c2',action='store_true',help='Development: expose an Agent-declared local depth edit and conditional candidate-view scores; not validated complete C2')
p.add_argument('--reconstruction-schedule', choices=('milestones','after_sweep'), default='milestones', help='Legacy fixed checkpoints, or first review after the initial sweep and then after each new completed observation')
p.add_argument('--initial-sweep-views',type=int,default=4,help='Completed held observations before first after_sweep review; --views is the total including later acquisition')
p.add_argument('--allow-early-first-review',action='store_true',help='Explicit legacy policy: let the Agent review before the declared initial sweep even while acquisition remains feasible')
p.add_argument('--max-model-rounds',type=int,default=10,help='Total online model-update rounds, including same-evidence edits; not the number of API calls inside a round')
p.add_argument('--same-evidence-edit-budget',type=int,default=1,help='Bounded model updates on unchanged evidence before requiring a resolved review action')
p.add_argument('--retain-motion-keyframes',action='store_true',help='Also retain independently registered, nonredundant motion views for reconstruction')
p.add_argument('--max-keyframes',type=int,default=32)
p.add_argument('--pregrasp-views',type=int,default=1,help='Sequential views from the sole wrist sensor before touching the object')
p.add_argument('--prepare-lift-view',action='store_true',help='Select a wrist stance reachable at both the measured table pose and the planned lift height')
p.add_argument('--precheck-held-visibility',action='store_true',help='Reject held joint segments whose known robot CAD occludes last registered landmarks before execution')
p.add_argument('--extended-views',action='store_true',help='Include larger holding turns, subject to normal feasibility/registration checks')
p.add_argument('--low-observer-views',action='store_true',help='Add horizontal/lower wrist-camera directions; retain distance and physical tracking gates')
p.add_argument('--close-observer-views',action='store_true',help='Add measured-center 23 cm closeup candidates; original IK, collision, visibility and registration checks still apply')
p.add_argument('--grasp-policy',choices=('legacy','measured_local','direct_agent'),default='legacy',
               help='direct_agent asks the model for a Cartesian action; legacy/measured_local use locally screened grasp candidates')
p.add_argument('--track-contact-motion',action='store_true',help='Development: ramp finger closure and observe contact motion every rendered frame; retain final registration checks')
p.add_argument('--contact-close-steps',type=int,default=96,help='Declared finger closing duration in physics steps; only with --track-contact-motion. Legacy is 96 steps at 120 Hz.')
p.add_argument('--contact-observe-steps',type=int,choices=(2,4,8),default=8,help='Sensor checks during finger closure; smaller intervals do not relax registration or authorize a grasp')
p.add_argument('--adaptive-lift-height',action='store_true',help='Development: preflight coupled lift and choose the highest feasible 8-16 cm target')
p.add_argument('--observer-detours',action='store_true',help='Development: preflight direct and bounded radial camera routes to the same optical endpoint')
p.add_argument('--inspection-order-recovery',action='store_true',help='Experimental: expanded camera paths and checked holder-first/coordinated alternatives; not validated as improving recorded failures')
p.add_argument('--inspection-height-search',action='store_true',help='Development: give every view policy bounded object-height alternatives from the measured post-lift state')
p.add_argument('--view-policy',choices=('legacy','fixed','angular_nbv','ordered'),default='legacy',help='ordered follows registered object-relative angular sectors; fixed/angular_nbv preserve previous comparison policies')
p.add_argument('--sweep-step-deg',type=int,choices=(20,30,45,60),default=30,help='Object-relative orbit spacing for ordered policy, plus two lateral checks; not a surface coverage certificate')
p.add_argument('--max-tracking-recoveries', type=int, default=2,
               help='Bounded physical returns to the last sensor-verified robot pose after a failed inspection motion')
p.add_argument('--max-inspection-attempts',type=int,help='Explicit candidate-attempt budget, independent of physical tracking recoveries; legacy default is 2*views+recoveries')
p.add_argument('--max-inspection-motion-steps',type=int,default=1800,help='Bound physics steps spent on one held inspection candidate before trying a different screened route')
p.add_argument('--transient-tracking-frames', type=int, default=0,
               help='Development option: skip at most this many consecutive rank-degenerate in-motion frames; never fuse them; the final subgoal still requires registration')
a = p.parse_args()
from runtime.initial_conditions import initial_object_state
try:initial_object_state((0.,0.,.8),(1.,0.,0.,0.),a.initial_offset_xy,a.initial_yaw_deg)
except ValueError as error:p.error(str(error))
if not 1<=a.pregrasp_views<=6:p.error('Pregrasp view count must be 1..6')
if a.pregrasp_views>1 and a.setup!='moving_observer':p.error('A fixed top camera cannot move before grasp; use one pregrasp view')
if a.grasp_policy=='direct_agent' and not a.agent_model:p.error('direct_agent requires --agent-model')
if a.view_policy=='ordered':
    required_ordered_views=360//a.sweep_step_deg+2
    if a.views<required_ordered_views:
        p.error(f'ordered sweep with {a.sweep_step_deg}° spacing requires at least {required_ordered_views} held views; increase --views or use --view-policy legacy')
if a.low_observer_views and a.setup!='moving_observer':p.error('Lower observer directions require the moving wrist camera')
if a.close_observer_views and a.setup!='moving_observer':p.error('Close observer directions require the moving wrist camera')
if not 1<=a.max_keyframes<=96:p.error('Keyframe limit must be 1..96')
if a.max_tracking_recoveries < 0:p.error('Tracking recovery count must be nonnegative')
if a.max_inspection_attempts is not None and not 1<=a.max_inspection_attempts<=96:p.error('Inspection attempt limit must be 1..96')
if not 240<=a.max_inspection_motion_steps<=12000:p.error('Inspection motion budget must be 240..12000 physics steps')
if not 0<=a.transient_tracking_frames<=3:p.error('Transient tracking window must be 0..3 frames')
if not 96<=a.contact_close_steps<=480:p.error('Contact closure duration must be 96..480 physics steps')
if not a.track_contact_motion and (a.contact_close_steps!=96 or a.contact_observe_steps!=8):
    p.error('Contact timing controls require --track-contact-motion')
if a.reconstruction_model and not a.reconstruct_code:p.error('--reconstruction-model requires --reconstruct-code')
if a.experimental_local_c2 and not (a.reconstruct_code and a.agent_model):p.error('Experimental local C2 requires code reconstruction and an action Agent')
if a.experimental_local_c2:os.environ['EXPERIMENTAL_LOCAL_C2']='1'
if a.reconstruct_code and not (a.reconstruction_model or a.agent_model):p.error('Code reconstruction requires an explicit model')
if a.max_model_rounds<1 or a.same_evidence_edit_budget<0:p.error('Invalid model/edit round budget')
if a.reconstruct_code and a.reconstruction_schedule=='after_sweep' and not 1<=a.initial_sweep_views<=a.views:
    p.error('Initial sweep must fit within the total view budget')
if a.agent_model and a.view_policy=='angular_nbv':p.error('Choose Agent or geometry-only view selection')
if not a.render_device.startswith('cuda:') or not a.render_device[5:].isdigit():
    p.error('Render device must be cuda:<GPU index>')
if (a.agent_model or a.reconstruct_code) and os.getenv('AGENT_OFFLINE_ONLY')=='1':p.error('Paid action or reconstruction model conflicts with offline-only mode')
if a.agent_model:
    os.environ['AGENT_MODEL']=a.agent_model
    os.environ['AGENT_ACTION_MODEL']=a.agent_model
    os.environ['AGENT_ACTION_REASONING_EFFORT']='high'
    os.environ['AGENT_RECONSTRUCTION_MODEL']=a.agent_model
    os.environ['AGENT_RECONSTRUCTION_REASONING_EFFORT']='high'
    os.environ['AGENT_REASONING_EFFORT']='high'
if a.reconstruct_code:
    os.environ['AGENT_RECONSTRUCTION_MODEL']=a.reconstruction_model or a.agent_model
    os.environ['AGENT_RECONSTRUCTION_REASONING_EFFORT']='high'
out = a.output.resolve()
if not a.frozen_child:
    from single_rgbd_snapshot import launch
    raise SystemExit(launch(out, sys.argv[1:]))
from single_rgbd_snapshot import validate_child
validate_child(out)
sys.argv = ['simulation.py', '--robot-policy', 'candidate', '--grasp-policy-input', 'legacy-geometry',
            '--no-api', '--headless', '--enable_cameras', '--sensor-mode', 'rgbd',
            '--output-dir', str(out), '--object', a.object, '--camera-width', str(a.width),
            '--camera-height', str(a.height), '--top-camera-focal-mm', '24',
            '--right-camera-focal-mm', '24','--device',a.render_device,
            '--kit_args',f'--/renderer/activeGpu={int(a.render_device[5:])} --/renderer/multiGpu/enabled=false']
if a.asset:
    sys.argv += ['--asset', str(a.asset.resolve())]
import simulation as sim_base
import numpy as np
import torch
import imageio.v2 as imageio
from scipy.spatial.transform import Rotation, Slerp
from runtime.camera_protocol import SingleCameraProtocol
from sensing.single_rgbd import SingleRGBDTracker, TrackingLost
from sensing.vision_geometry import transform, pose_fields, unproject
from motion.franka_camera_ik import FrankaCameraIK
from motion.dual_arm_safety import DualArmSafety,held_route_rejection
from motion.wrist_camera import quaternion_wxyz
from sensing.perception_client import refresh_rendered_cameras
from evaluation.simulation_evaluation import SimulationEvaluation
from sensing.reconstruction_keyframes import ReconstructionKeyframes


class JointTargetNotReached(RuntimeError):
    """A checked command did not converge in physics; never accept its endpoint."""


def main():
    started = time.monotonic()
    import hashlib, shutil
    source_manifest={}
    for source in [ROOT/'scripts/run_single_rgbd_sim.py',*sorted((ROOT/'src').rglob('*.py'))]:
        relative=source.relative_to(ROOT)
        destination=out/'source_snapshot'/relative
        destination.parent.mkdir(parents=True,exist_ok=True)
        shutil.copy2(source,destination)
        source_manifest[str(relative)]=hashlib.sha256(source.read_bytes()).hexdigest()
    (out/'source_snapshot'/'sha256.json').write_text(json.dumps(source_manifest,indent=2))
    protocol = SingleCameraProtocol(a.setup)
    manifest = dict(protocol.manifest(),
                    policy=('direct_agent_cartesian_action' if a.grasp_policy=='direct_agent'
                            else 'local_measured_depth_pilot'), API_calls=0,
                    new_robot_episode=True, formal_benchmark=False, language_grounding=False,
                    target_assumption='Single isolated object in calibrated table workspace',
                    focal_length_mm=24, image_size=[a.width, a.height], top_height_m=a.top_height,
                    grasp_approach=a.grasp_approach,
                    max_steps=a.max_steps, requested_views=a.views, GT_for_policy=False,
                    max_tracking_recoveries=a.max_tracking_recoveries,
                    transient_tracking_frames=a.transient_tracking_frames,
                    retain_motion_keyframes=a.retain_motion_keyframes,view_policy=a.view_policy,fixed_grasp=a.fixed_grasp,
                    pregrasp_views=a.pregrasp_views,max_keyframes=a.max_keyframes,extended_views=a.extended_views,grasp_policy=a.grasp_policy,
                    render_device=a.render_device,physics_device='cpu')
    manifest['prepare_lift_view']=a.prepare_lift_view
    manifest['precheck_held_visibility']=a.precheck_held_visibility
    manifest['low_observer_views']=a.low_observer_views
    manifest['source_execution']='private_frozen_source_tree'
    manifest.update(reconstruction_schedule=a.reconstruction_schedule,
        initial_sweep_views=a.initial_sweep_views,allow_early_first_review=a.allow_early_first_review,max_model_rounds=a.max_model_rounds,
        same_evidence_edit_budget=a.same_evidence_edit_budget,
        task_scope='acquisition_and_code_review' if a.reconstruct_code else 'acquisition_only')
    manifest.update(action_agent_enabled=bool(a.agent_model),reconstruction_enabled=a.reconstruct_code,
        reconstruction_model=(a.reconstruction_model or a.agent_model) if a.reconstruct_code else None,
        modeling_backend='Blender_code' if a.reconstruct_code else None)
    manifest.update(reconstruction_camera='top' if a.setup=='fixed_top' else 'wrist_right',
        reconstruction_camera_count=1,
        grasp_decision_owner=('direct_agent_cartesian_action' if a.grasp_policy=='direct_agent' else
                              'fixed_measured_grasp' if a.fixed_grasp else
                              'agent_selects_screened_measured_candidate' if a.agent_model else 'local_measured_grasp_selector'),
        grasp_policy_claim=('Agent directly proposes a Cartesian approach/contact action; workspace, IK, collision, descent and contact verification remain deterministic'
                            if a.grasp_policy=='direct_agent' else
                            'Agent chooses among screened feasible measured contacts; IK, collision, descent and contact verification remain deterministic'
                            if a.agent_model and not a.fixed_grasp else
                            'No Agent grasp decision in this episode; measured local selector/fixed grasp is used'))
    if a.agent_model:
        manifest.update(policy='model_candidate_selection_with_measured_tools', model=a.agent_model,
                        reasoning_effort='high', modeling_backend='Blender_code' if a.reconstruct_code else None)
        manifest.pop('API_calls',None)
    if a.reconstruct_code:manifest.pop('API_calls',None)
    manifest['track_contact_motion']=a.track_contact_motion
    manifest['contact_close_steps']=a.contact_close_steps
    manifest['contact_observe_steps']=a.contact_observe_steps
    manifest['adaptive_lift_height']=a.adaptive_lift_height
    manifest['observer_detours']=a.observer_detours
    manifest['inspection_order_recovery']=a.inspection_order_recovery
    manifest['inspection_height_search']=a.inspection_height_search
    manifest['max_inspection_attempts']=a.max_inspection_attempts
    manifest['max_inspection_motion_steps']=a.max_inspection_motion_steps
    manifest['close_observer_views']=a.close_observer_views
    (out/'protocol.json').write_text(json.dumps(manifest, indent=2))
    (out/'capabilities.json').write_text(json.dumps(dict(holding_yaw_supported=True,
        sensor_protocol=protocol.manifest(),holding_control='Coupled <=1cm/5deg holder and observer substeps, with depth registration at every subgoal; fixed_top leaves right arm stationary.'),indent=2))
    cfg = sim_base.SceneCfg(num_envs=1, env_spacing=2., replicate_physics=True)
    initial_pos,initial_rot=initial_object_state(cfg.object.init_state.pos,cfg.object.init_state.rot,
        a.initial_offset_xy,a.initial_yaw_deg)
    cfg.object.init_state.pos=tuple(initial_pos);cfg.object.init_state.rot=tuple(initial_rot)
    (out/'evaluation').mkdir(exist_ok=True)
    (out/'evaluation'/'initial_condition.json').write_text(json.dumps(dict(
        offset_xy_m=a.initial_offset_xy,yaw_deg=a.initial_yaw_deg,configured_position_m=initial_pos,
        configured_quaternion_wxyz=initial_rot,
        scope='Experiment initialization only; never supplied to tracking or action/model prompts. Actual poses still require sensor registration.'),indent=2))
    from motion.observer_motion import PARKED,joint_targets_for_move
    for i,value in enumerate(PARKED,1):cfg.right_robot.init_state.joint_pos[f'panda_joint{i}']=float(value)
    cfg.object.spawn.usd_dir = str(out/'simulator_cache')
    cfg.object.spawn.force_usd_conversion = True
    cfg.left_wrist_camera = None
    if a.setup == 'fixed_top':
        cfg.wrist_camera = None;cfg.camera_housing = None
    else:
        cfg.top_camera = None
    sim = sim_base.sim_utils.SimulationContext(sim_base.sim_utils.SimulationCfg(
        use_fabric=False, dt=1/120, render_interval=8, device='cpu',
        physics_material=sim_base.sim_utils.RigidBodyMaterialCfg(static_friction=.9, dynamic_friction=.8)))
    from isaacsim.core.simulation_manager import SimulationManager
    SimulationManager.enable_fabric(False)
    scene = sim_base.InteractiveScene(cfg)
    sim.reset();scene.reset();dt=sim.get_physics_dt()
    import carb
    settings=carb.settings.get_settings()
    (out/'renderer.json').write_text(json.dumps(dict(requested_device=a.render_device,
        active_gpu=settings.get('/renderer/activeGpu'),
        multi_gpu_enabled=settings.get('/renderer/multiGpu/enabled')),indent=2))
    left, right = scene['left_robot'], scene['right_robot']
    camera = scene['top_camera' if a.setup == 'fixed_top' else 'wrist_camera']
    if a.setup == 'fixed_top':
        camera.set_world_poses_from_view(torch.tensor([[0., -.02, a.top_height]]), torch.tensor([[0., 0., .90]]))
    robots = (left, right)
    entities = []
    finger_ids = []
    for name, robot in zip(('left_robot', 'right_robot'), robots):
        entity = sim_base.SceneEntityCfg(name, joint_names=['panda_joint.*'], body_names=['panda_hand'])
        entity.resolve(scene);entities.append(entity)
        finger_ids.append(robot.find_joints(['panda_finger_joint.*'])[0])
        robot.write_joint_state_to_sim(robot.data.default_joint_pos.clone(), torch.zeros_like(robot.data.default_joint_vel))
        robot.set_joint_position_target(robot.data.default_joint_pos.clone())
    q = lambda i: robots[i].data.joint_pos[0, entities[i].joint_ids].detach().cpu().numpy().copy()
    hand = lambda i: transform(robots[i].data.body_pos_w[0, entities[i].body_ids[0]].detach().cpu().numpy(),
                              robots[i].data.body_quat_w[0, entities[i].body_ids[0]].detach().cpu().numpy())
    roots = [(r.data.root_pos_w[0].detach().cpu().numpy(), r.data.root_quat_w[0].detach().cpu().numpy()) for r in robots]
    safety = DualArmSafety(*roots,camera_arms=(False,a.setup=='moving_observer'));ik=FrankaCameraIK()
    evaluation = SimulationEvaluation(scene['object'], out, sim_base.args_cli.object,
                                      sim_base.args_cli.object_scale,
                                      sim_base.custom_asset['reference_mesh'] if sim_base.custom_asset else None)
    tracker = SingleRGBDTracker()
    keyframes = ReconstructionKeyframes(max_frames=a.max_keyframes)
    from policy.agent_gateway import AstraAgent
    from policy.online_reconstruction import OnlineReconstructor,pending_measurements
    from policy.inspection_cycle import review_due,inspection_failure,review_candidate
    agent=AstraAgent(enabled=True,audit_path=out/'agent_api.jsonl') if a.agent_model else None
    online=OnlineReconstructor(out,max_rounds=a.max_model_rounds) if a.reconstruct_code else None
    acquired_views=0
    if online and agent:
        from policy.evidence_replanning import replan_evidence
        online.replan=lambda feedback,state:replan_evidence(agent,out,feedback,state,remaining_views=a.views-acquired_views)
    feedback=None
    evidence_action=None
    initial_right=q(1);commands=[q(0), q(1)];step=0;closed=False;held=False;phase='settle';closure_start_step=None
    last_verified_joints=None;last_support=None;tracking_recoveries=0
    records=[];events=[];audits=[];grasp_success=False;abort=None
    (out/'rgb').mkdir(exist_ok=True);(out/'depth').mkdir(exist_ok=True);(out/'masks').mkdir(exist_ok=True)
    writer=imageio.get_writer(out/'rollout.mp4', fps=15, codec='libx264')

    def advance(count, targets=None, track=False):
        nonlocal step, commands
        transient_failures=0
        if targets is None:targets=commands
        protocol.validate_action(initial_right, targets[1])
        for _ in range(count):
            if step >= a.max_steps:
                raise RuntimeError('step_budget_exhausted')
            for i, robot in enumerate(robots):
                delta=np.asarray(targets[i])-commands[i]
                commands[i]+=delta*min(1., .008/max(np.max(np.abs(delta)), 1e-8))
                robot.set_joint_position_target(torch.tensor(commands[i], dtype=torch.float32).reshape(1,7), joint_ids=entities[i].joint_ids)
                opening=0. if i==0 and closed else .04
                if i==0 and closed and a.track_contact_motion and closure_start_step is not None:
                    opening=.04*max(0.,1.-(step-closure_start_step)/a.contact_close_steps)
                robot.set_joint_position_target(torch.tensor([[opening, opening]]), joint_ids=finger_ids[i])
            scene.write_data_to_sim();sim.step();scene.update(dt);step+=1
            if step%8==0:
                camera.update(8*dt)
                writer.append_data(sim_base.rgb_np(camera.data.output['rgb'][0]))
            if step%24==0:
                evaluation.record(step)
                audits.append(dict(step=step, phase=phase, left=q(0).tolist(), right=q(1).tolist(),
                                   left_command=commands[0].tolist(),right_command=commands[1].tolist()))
            if step%240==0:print(json.dumps(dict(step=step,phase=phase,accepted_records=len(records))),flush=True)
            # Contact can move the object before it is rigidly held. Keep the
            # sensor registration current instead of comparing one final image
            # with a pre-contact anchor several seconds old. Failed intermediate
            # observations are never fused; the existing final check remains.
            if a.track_contact_motion and phase in ('descend','close') and step%(a.contact_observe_steps if phase=='close' else 24)==0:
                report,*_=observe(required=False,keep=False)
                if not report['accepted']:
                    events.append(dict(step=step,action='contact_frame_not_fused',reason=report['reason'],GT_read=False))
            if track and step%48==0:
                report,*_=observe(required=False,keep=False)
                if report['accepted']:transient_failures=0
                else:
                    transient_failures+=1
                    if (report['reason']!='surface_pose_underconstrained' or
                            transient_failures>a.transient_tracking_frames):
                        raise TrackingLost('registration_'+report['reason'])
                    events.append(dict(step=step,action='defer_rank_degenerate_motion_frame',
                        consecutive_frames=transient_failures,frame_fused=False,
                        endpoint_registration_required=True,GT_read=False))

    def observe(required=True, keep=True):
        nonlocal last_verified_joints,last_support
        refresh_rendered_cameras(sim, [camera])
        rgb=sim_base.rgb_np(camera.data.output['rgb'][0]);depth=sim_base.depth_np(camera.data.output['distance_to_image_plane'][0])
        k=camera.data.intrinsic_matrices[0].detach().cpu().numpy()
        grippers=[dict(arm=name,hand_pose_world=hand(i).tolist(),finger_positions_m=robots[i].data.joint_pos[0,finger_ids[i]].detach().cpu().numpy().tolist()) for i,name in enumerate(('left','right'))]
        for i,state in enumerate(grippers):
            measured=q(i)
            state.update(arm_joints_rad=measured.tolist(),arm_state_source='synchronized_measured_joint_FK',
                arm_link_poses_world={name:pose.tolist() for name,pose in ik.link_transforms(measured,*roots[i]).items()
                    if name in {'panda_link'+str(j) for j in range(8)}})
        arm_spheres=[]
        for i in (0,1):
            centers,radii,labels=safety.envelopes(q(i),i)
            arm_spheres.extend(dict(center=c.tolist(),radius=float(r),link=label) for c,r,label in zip(centers,radii,labels) if label.startswith('panda_link'))
        record=dict(camera=protocol.camera, sensor_mode='rgbd',step=step,robot_state_step=step,timestamp_s=step*dt,
                    camera_pos_xyz=camera.data.pos_w[0].detach().cpu().numpy().tolist(),
                    camera_quat_wxyz=camera.data.quat_w_ros[0].detach().cpu().numpy().tolist(),
                    intrinsics=[float(k[0,0]),float(k[1,1]),float(k[0,2]),float(k[1,2])],robot_grippers=grippers,robot_arm_spheres=arm_spheres,
                    phase='held' if held else ('pregrasp_occluded' if closed or phase in ('approach','descend') else 'pregrasp'),
                    robot_action_phase=phase,gripper_closed=closed)
        report,mask=tracker.observe(record,rgb,depth,hand(0),held=held)
        events.append(dict(step=step,phase=phase,observation=report,foreground_pixels=int(mask.sum())))
        name=f'{len(events):04d}_{step:06d}'
        imageio.imwrite(out/'rgb'/f'{name}.png',rgb);np.save(out/'depth'/f'{name}.npy',depth);np.save(out/'masks'/f'{name}.npy',mask)
        record.update(rgb=str(out/'rgb'/f'{name}.png'),depth_npy=str(out/'depth'/f'{name}.npy'),mask_npy=str(out/'masks'/f'{name}.npy'),
                      target_visible=bool(mask.sum()>120),registration_valid=report['accepted'],tracking_valid=report['accepted'],
                      mask_source='Calibrated workspace depth foreground and synchronized full robot visual CAD exclusion; no instance labels')
        protocol.validate_records([record])
        if report['accepted']:
            if held:
                last_verified_joints=[q(0).copy(),q(1).copy()]
                if a.precheck_held_visibility:
                    points=unproject(record,depth,mask)
                    points=points[np.linspace(0,len(points)-1,min(500,len(points))).astype(int)]
                    measured_hand=hand(0)
                    last_support=dict(record=record.copy(),image_shape=depth.shape,
                        points_hand=(points-measured_hand[:3,3])@measured_hand[:3,:3])
            record.update(pose_fields(tracker.pose),object_pose_source='visual_tracking' if held else 'calibrated_multiview_initialization',
                          pose_estimation_method='single_RGBD_measured_registration' if held else 'single_RGBD_initial_measured_frame')
            selected,keyframe_audit=keyframes.consider(record,int(mask.sum()))
            record['keyframe_selection']=keyframe_audit
            keep=keep or (a.retain_motion_keyframes and selected)
            if keep:records.append(record)
            if not evaluation.started:evaluation.initialize(tracker.pose)
        record['retained_for_reconstruction']=bool(report['accepted'] and keep)
        with (out/'tracking_observations.jsonl').open('a') as stream:
            stream.write(json.dumps(record)+'\n')
        if required and not report['accepted']:
            raise TrackingLost('registration_'+report['reason'])
        return report,record,mask,rgb,depth

    # Set for one held inspection candidate; None keeps grasp/lift motions
    # governed by their existing phase budgets.
    inspection_motion_start_step=None

    def move(left_goal=None,right_goal=None,track=False):
        if (inspection_motion_start_step is not None and phase.startswith('observe_')
                and step-inspection_motion_start_step > a.max_inspection_motion_steps):
            raise JointTargetNotReached('inspection_motion_budget_exhausted')
        targets=joint_targets_for_move(commands,left_goal,right_goal)
        if a.setup=='fixed_top':targets[1]=initial_right.copy()
        protocol.validate_action(initial_right,targets[1])
        # Contact approach allows the conservative fingertip sphere to approach
        # the table; full inter-arm and nonlocal self-clearance remain checked.
        path=[]
        for alpha in np.linspace(0,1,max(2,int(max(np.max(abs(targets[0]-q(0))),np.max(abs(targets[1]-q(1))))/.025)+1)):
            check=safety.check(q(0)+(targets[0]-q(0))*alpha,q(1)+(targets[1]-q(1))*alpha)
            # The initial contact/lift may start with conservative fingertip
            # spheres overlapping the support plane. Inspection has no such
            # table-contact allowance; require the full existing clearance.
            if held and phase not in ('close','verify_contact_probe','lift') and held_route_rejection(check):
                raise ValueError(held_route_rejection(check)+':'+json.dumps(check))
            if check['inter_arm_clearance_m']<.025 or check['self_clearance_m']<0:
                raise ValueError('robot_path_clearance_rejected:'+json.dumps(check))
            path.append(check)
        events.append(dict(step=step,phase=phase,action='joint_route',path_samples=len(path)))
        if track and held and a.precheck_held_visibility and last_support is not None and phase != 'lift':
            from motion.inspection_visibility import held_path_visibility
            visibility=held_path_visibility(ik,roots,[q(0),q(1)],targets,last_support,fixed_camera=a.setup=='fixed_top')
            events.append(dict(step=step,phase=phase,action='predicted_held_path_visibility',**visibility))
            if not visibility['accepted']:raise ValueError('held_path_visibility_rejected')
        elif track and held and a.precheck_held_visibility and last_support is not None and phase == 'lift':
            events.append(dict(step=step,phase=phase,action='predicted_held_path_visibility_skipped',
                reason='Lift keeps the observer fixed; the conservative CAD frustum precheck can reject a path that the synchronized RGB-D registration accepts.',
                runtime_registration_required=True,GT_read=False))
        advance(max(80,int(max(np.max(abs(targets[0]-commands[0])),np.max(abs(targets[1]-commands[1])))/.008)+70),targets,track)
        if max(np.max(abs(targets[0]-q(0))),np.max(abs(targets[1]-q(1))))>.035:
            events.append(dict(step=step,phase=phase,action='joint_target_rejected',
                measured_joints=[q(0).tolist(),q(1).tolist()],target_joints=[np.asarray(v).tolist() for v in targets],
                maximum_error_rad=[float(np.max(abs(targets[i]-q(i)))) for i in (0,1)],
                joint_velocity_rad_s=[robots[i].data.joint_vel[0,entities[i].joint_ids].detach().cpu().numpy().tolist() for i in (0,1)],
                applied_torque_nm=[robots[i].data.applied_torque[0,entities[i].joint_ids].detach().cpu().numpy().tolist() for i in (0,1)],
                joint_limits_rad=[robots[i].data.joint_pos_limits[0,entities[i].joint_ids].detach().cpu().numpy().tolist() for i in (0,1)]))
            raise JointTargetNotReached('joint_target_not_reached')

    def move_held(focus_goal, rotation_goal, *, move_observer_with_object=True):
        """Move in <=1 cm/5 degree steps, keeping the sole observer with the object.

        The hand/object relation initializes the camera target only. Every
        substep must register measured depth; failed registration stops motion.
        """
        start_hand=hand(0);start_focus=tracker.pose[:3,3].copy()
        local_offset=start_hand[:3,:3].T@(start_focus-start_hand[:3,3])
        start_rotation=Rotation.from_matrix(start_hand[:3,:3])
        end_rotation=Rotation.from_matrix(rotation_goal)
        angle=(end_rotation*start_rotation.inv()).magnitude()
        count=max(1,int(np.ceil(np.linalg.norm(focus_goal-start_focus)/.01)),int(np.ceil(angle/np.radians(5))))
        rotations=Slerp([0,1],Rotation.from_matrix(np.stack([start_hand[:3,:3],rotation_goal])))
        eye_offset=camera.data.pos_w[0].detach().cpu().numpy()-start_focus
        for fraction in np.linspace(0,1,count+1)[1:]:
            focus=start_focus+fraction*(focus_goal-start_focus)
            rotation=rotations(fraction).as_matrix()
            left_goal=ik.solve_hand(q(0),focus-rotation@local_offset,rotation,*roots[0])
            right_goal=None
            if a.setup=='moving_observer' and move_observer_with_object:
                right_goal=ik.solve(q(1),focus+eye_offset,focus,*roots[1])['joints']
            move(left_goal=left_goal,right_goal=right_goal,track=True)
            observe(keep=False)

    def execute_coordinated_inspection(plan):
        """Execute one preflighted joint sequence with the normal runtime gates."""
        for left_goal,right_goal in plan['joint_waypoints']:
            move(left_goal=np.asarray(left_goal),right_goal=np.asarray(right_goal),track=True)
            observe(keep=False)

    def move_observer(eye_goal):
        """Use short overlapping Cartesian camera moves instead of one joint jump."""
        eye=camera.data.pos_w[0].detach().cpu().numpy().copy()
        waypoints=[np.asarray(eye_goal)]
        if a.observer_detours:
            from motion.observer_detour import plan_observer_detour,ObserverRouteUnavailable
            try:
                route=plan_observer_detour(ik,safety,roots,q(0),q(1),eye,eye_goal,tracker.pose[:3,3],expanded=a.inspection_order_recovery)
            except ObserverRouteUnavailable as error:
                events.append(dict(step=step,action='observer_route_rejected',rejected=error.rejected,
                    joints=[q(0).tolist(),q(1).tolist()],eye=eye.tolist(),goal=np.asarray(eye_goal).tolist(),
                    focus=tracker.pose[:3,3].tolist(),GT_read=False))
                raise
            events.append(dict(step=step,action='observer_route_preflight',**route))
            waypoints=[np.asarray(p) for p in route['waypoints']]
        for waypoint in waypoints:
            eye=camera.data.pos_w[0].detach().cpu().numpy().copy()
            count=max(1,int(np.ceil(np.linalg.norm(waypoint-eye)/.015)))
            for fraction in np.linspace(0,1,count+1)[1:]:
                goal=ik.solve(q(1),eye+(waypoint-eye)*fraction,tracker.pose[:3,3],*roots[1])
                move(right_goal=goal['joints'],track=True)
                observe(keep=False)

    def recover_tracking(cause='registration_failed'):
        """Physically undo an inspection step, then require fresh RGB-D evidence.

        Returning joints does not certify an object pose: slip/drop may have
        occurred. No rejected frame is fused and no simulator object pose is read.
        """
        nonlocal phase,tracking_recoveries
        if last_verified_joints is None or tracking_recoveries>=a.max_tracking_recoveries:
            raise RuntimeError('tracking_recovery_unavailable_or_budget_exhausted:'+cause)
        tracking_recoveries+=1
        target=[v.copy() for v in last_verified_joints]
        failed_phase=phase;phase='tracking_recovery'
        events.append(dict(step=step,action='return_to_last_verified_robot_pose',
            recovery_attempt=tracking_recoveries,cause=cause,joint_targets=[v.tolist() for v in target],
            GT_read=False,object_pose_writes=False))
        move(left_goal=target[0],right_goal=target[1],track=False)
        advance(48)
        report,*_=observe(required=False,keep=False)
        events.append(dict(step=step,action='tracking_recovery_result',
            recovery_attempt=tracking_recoveries,accepted=report['accepted'],
            registration_reason=report['reason']))
        phase=failed_phase
        if not report['accepted']:raise RuntimeError('physical_tracking_recovery_failed')

    def hold_after_missed_target():
        """Cancel the unreachable command, then verify the actual holding pose.

        Do not loosen target tolerance or count the attempted view as complete.
        If registration is lost, the existing physical recovery is still needed.
        """
        from motion.recovery_decision import registered_hold_allowed
        measured=[q(0),q(1)];check=safety.check(*measured)
        if held_route_rejection(check):
            raise RuntimeError('joint_target_failure_at_unsafe_measured_pose')
        # Physical position control only; no joint/object state teleportation.
        move(left_goal=measured[0],right_goal=measured[1],track=False)
        advance(48)
        report,*_=observe(required=False,keep=False)
        check=safety.check(q(0),q(1))
        accepted=registered_hold_allowed(check,report)
        events.append(dict(step=step,action='missed_target_registered_hold',
            accepted=accepted,registration_reason=report['reason'],clearance=check,
            original_goal_completed=False,GT_read=False,object_pose_writes=False))
        if held_route_rejection(check):
            raise RuntimeError('joint_target_hold_clearance_failed')
        if not accepted:recover_tracking(cause='joint_target_not_reached_then_registration_'+report['reason'])

    try:
        advance(120)
        if a.setup=='moving_observer':
            phase='initial_observer_view'
            goal=ik.solve(q(1),np.array([.28,-.18,.98]),np.array([0.,0.,.82]),*roots[1])
            move(right_goal=goal['joints'])
        phase='initial_observation'
        report,rec,mask,rgb,depth=observe()
        points=unproject(rec,depth,mask)
        pregrasp_packets=[points]
        # The sole sensor can collect distinct views before grasp. Camera poses
        # come from robot calibration; target registration still needs images.
        attempted_pregrasp=set()
        for pre_index in range(18 if a.pregrasp_views>1 else 0):
            if len(pregrasp_packets)>=a.pregrasp_views:break
            phase=f'pregrasp_observe_{len(pregrasp_packets)}'
            focus=tracker.pose[:3,3].copy();feasible=[]
            from motion.inspection_candidates import angular_novelty
            for azimuth in (-65,-45,-25,-5,15,35,55,75):
                for radius,height in ((.28,.22),(.28,.14),(.24,.30),(.34,.22)):
                    key=(azimuth,radius,height)
                    if key in attempted_pregrasp:continue
                    angle=np.radians(azimuth);eye=focus+np.array([radius*np.cos(angle),radius*np.sin(angle),height])
                    try:
                        goal=ik.solve(q(1),eye,focus,*roots[1]);check=safety.check(q(0),goal['joints'])
                        if check['inter_arm_clearance_m']<.025 or check['self_clearance_m']<0:continue
                    except ValueError:continue
                    gain=angular_novelty(eye,tracker.pose[:3,:3],records,focus)
                    if gain<7.5:continue
                    feasible.append((gain/(1+.2*np.linalg.norm(goal['joints']-q(1))),key,goal))
            if not feasible:break
            _,key,goal=max(feasible,key=lambda x:x[0]);attempted_pregrasp.add(key)
            try:move(right_goal=goal['joints'])
            except ValueError as error:
                events.append(dict(step=step,action='pregrasp_view_rejected',candidate=key,reason=str(error)));continue
            advance(24);proposal=observe(required=False)
            if not proposal[0]['accepted']:continue
            report,rec,mask,rgb,depth=proposal
            pregrasp_packets.append(unproject(rec,depth,mask))
        if len(pregrasp_packets)<a.pregrasp_views:raise RuntimeError(f'pregrasp_plan_incomplete_{len(pregrasp_packets)}_of_{a.pregrasp_views}')
        if a.prepare_lift_view and a.setup=='moving_observer':
            # A reachable table photograph may become unreachable when its
            # offset is carried upwards. Check future sensor reach BEFORE contact.
            phase='prepare_lift_observer';focus=tracker.pose[:3,3].copy();stances=[]
            for azimuth in (-40,-20,0,20,40):
                angle=np.radians(azimuth);offset=np.array([.28*np.cos(angle),.28*np.sin(angle),.14])
                try:
                    goal=ik.solve(q(1),focus+offset,focus,*roots[1]);seed=goal['joints']
                    for height in np.linspace(focus[2],max(1.08,focus[2]+.16),6):
                        future=focus.copy();future[2]=height
                        seed=ik.solve(seed,future+offset,future,*roots[1])['joints']
                    stances.append((np.linalg.norm(goal['joints']-q(1)),azimuth,goal))
                except ValueError:continue
            if not stances:raise RuntimeError('no_observer_stance_reachable_through_lift')
            executed=False
            for _,azimuth,goal in sorted(stances,key=lambda x:x[0]):
                try:move(right_goal=goal['joints'])
                except ValueError:continue
                advance(24);proposal=observe(required=False)
                if not proposal[0]['accepted']:continue
                report,rec,mask,rgb,depth=proposal
                events.append(dict(step=step,action='observer_lift_stance_selected',azimuth_deg=azimuth,
                    checked_focus_height_m=max(1.08,focus[2]+.16),GT_read=False))
                executed=True;break
            if not executed:raise RuntimeError('observer_lift_stance_path_or_registration_failed')
        points=np.concatenate(pregrasp_packets)
        direct_action=None
        grasp_delta=0.
        if a.grasp_policy=='direct_agent':
            # No locally generated contact candidate is supplied.  The model
            # receives only calibrated RGB-D evidence and measured robot state,
            # then proposes the Cartesian action that the local executor will
            # validate with IK, collision and registration gates.
            latest=records[-1]
            direct_observation=dict(phase='direct_grasp',object=a.object,
                camera_pose_world={'position_xyz':latest['camera_pos_xyz'],
                                   'quaternion_wxyz':latest['camera_quat_wxyz']},
                intrinsics=latest['intrinsics'],image_size=[a.width,a.height],
                robot_joints_rad=[q(0).tolist(),q(1).tolist()],
                left_hand_pose_world=hand(0).tolist(),right_hand_pose_world=hand(1).tolist(),
                gripper_opening_m=float(robots[0].data.joint_pos[0,finger_ids[0]].sum().item()),
                workspace_bounds_world={'x_m':[-.55,.55],'y_m':[-.55,.55],
                                       'contact_z_m':[.70,1.30],'approach_z_m':[.72,1.40]},
                sensor_protocol=protocol.manifest(),
                goal='Return a direct vertical grasp action in world coordinates. Do not return a candidate id.')
            # Keep the direct-action request bounded: the full pregrasp RGB-D
            # history remains on disk, while one current registered RGB image
            # avoids transport failures from concatenating several 960x720
            # base64 payloads in a single planner call.
            direct_images=[Path(latest['rgb'])]
            direct_action=agent.choose_direct_grasp(direct_observation,direct_images)
            q_world=np.asarray(direct_action['hand_quaternion_wxyz'],dtype=float)
            rotation=Rotation.from_quat(q_world[[1,2,3,0]]).as_matrix()
            contact=np.asarray(direct_action['contact_position_world'],dtype=float)
            above=np.asarray(direct_action['approach_position_world'],dtype=float)
            events.append(dict(step=step,action='direct_agent_grasp_action',
                action_payload={k:direct_action[k] for k in ('tool','approach_position_world',
                    'contact_position_world','hand_quaternion_wxyz','close_gripper','reason')},
                GT_read=False,local_candidate_generation=False))
        else:
            if a.pregrasp_views>1 or a.grasp_policy=='measured_local':
                _,unique=np.unique(np.floor(points/.0015).astype(np.int64),axis=0,return_index=True);points=points[unique]
            center=np.median(points,axis=0);xy=points[:,:2]-center[:2]
            _,vectors=np.linalg.eigh(xy.T@xy/max(1,len(xy)))
            minor=vectors[:,0];yaw=np.arctan2(minor[1],minor[0])-np.pi/2
            # Equivalent jaw axis, choose the smaller wrist rotation.
            yaw=(yaw+np.pi/2)%np.pi-np.pi/2
        if direct_action is None and agent and not a.fixed_grasp and a.grasp_policy=='legacy':
            options=[dict(candidate_id=f'grasp_{i}',tool='grasp_object',yaw_rad=float(yaw+turn),height_adjustment_m=height)
                     for i,(turn,height) in enumerate([(0,0),(0,.01),(0,-.01),(np.pi/2,0)])]
            for option in options:
                closing_axis=np.array([-np.sin(option['yaw_rad']),np.cos(option['yaw_rad'])])
                projected=points[:,:2]@closing_axis
                option['measured_jaw_span_m']=float(np.quantile(projected,.95)-np.quantile(projected,.05))
            options=[v for v in options if v['measured_jaw_span_m']<.075]
            if not options:raise RuntimeError('no_measured_grasp_within_finger_width')
            choice=agent.choose_action(dict(phase='grasp',sensor_protocol=protocol.manifest(),
                measured_bounds=report.get('initial_bounds'),table_height_m=.75,
                candidate_definition='Yaw determines jaw closing axis; height adjustment changes a measured-surface-derived contact pose. Physical contact only; no attachment.'),
                options,[Path(rec['rgb'])])
            yaw=choice['yaw_rad'];grasp_delta=choice['height_adjustment_m'];events.append(dict(step=step,agent_action=choice))
        if direct_action is None:
            rotation=Rotation.from_euler('z',yaw).as_matrix()@Rotation.from_euler('x',np.pi).as_matrix()
            from motion.grasp_contact import contact_poses
            rotation,contact,above=contact_poses(center,points,rotation,a.grasp_approach,grasp_delta)
        if a.grasp_policy=='measured_local':
            from motion.grasp_contact import measured_local_candidates,screen_contact_route
            candidates=measured_local_candidates(points)
            feasible=[];rejected=[]
            for candidate in candidates:
                try:
                    candidate['route_screen']=screen_contact_route(ik,safety,q(0),q(1),roots[0],candidate)
                    feasible.append(candidate)
                except ValueError as error:rejected.append(dict(candidate_id=candidate['candidate_id'],reason=str(error)))
                if len(feasible)>=8:break
            events.append(dict(step=step,action='measured_grasp_screening',feasible=feasible,rejected=rejected,GT_read=False))
            if not feasible:raise RuntimeError('no_feasible_measured_local_grasp')
            if agent and not a.fixed_grasp:
                selected=agent.choose_action(dict(phase='local_contact_grasp',sensor_protocol=protocol.manifest(),
                    goal='Choose a feasible measured contact grasp while keeping useful inspection surfaces visible.'),feasible,[Path(rec['rgb'])])
            else:selected=feasible[0]
            rotation=np.array(selected['rotation']);contact=np.array(selected['contact']);above=np.array(selected['above'])
        events.append(dict(step=step,action='grasp_contact_execution',approach=a.grasp_approach,
            selected_height_adjustment_m=grasp_delta,contact_position_m=contact.tolist(),
            approach_position_m=above.tolist(),contact_rotation=rotation.tolist()))
        phase='approach'
        goal=ik.solve_hand(q(0),above,rotation,*roots[0]);move(left_goal=goal)
        phase='descend'
        for alpha in np.linspace(.25,1,4):
            goal=ik.solve_hand(q(0),above+(contact-above)*alpha,rotation,*roots[0]);move(left_goal=goal)
        phase='close';closed=True;closure_start_step=step
        advance(a.contact_close_steps+24 if a.track_contact_motion else 120)
        # Registration must validate the moved target; no simulator pose fallback.
        report,*_=observe(required=False)
        tracker.lock(hand(0));held=True
        if not report['accepted']:
            opening=float(left.data.joint_pos[0,finger_ids[0]].sum())
            if opening<.003:raise RuntimeError('empty_gripper_after_unverified_closure')
            # A bounded contact-verification action may reveal the object;
            # no map is integrated from its hand-propagated pose.
            phase='verify_contact_probe'
            raised=hand(0)[:3,3]+np.array([0,0,.03])
            goal=ik.solve_hand(q(0),raised,rotation,*roots[0]);move(left_goal=goal)
            if a.setup=='fixed_top':
                contact_rotation=rotation.copy()
                # A 20-degree turn can leave the whole object behind the palm
                # in a top image. Search bounded revealing poses, checking the
                # actual sensor after each; never fuse hand-propagated poses.
                for angle in (20,35,50,65):
                    probe_rotation=Rotation.from_euler('y',angle,degrees=True).as_matrix()@contact_rotation
                    goal=ik.solve_hand(q(0),raised,probe_rotation,*roots[0]);move(left_goal=goal)
                    rotation=probe_rotation;advance(48);report,*_=observe(required=False)
                    events.append(dict(step=step,action='top_visibility_probe',angle_deg=angle,
                        registration_accepted=report['accepted'],GT_read=False,object_pose_writes=False))
                    if report['accepted']:break
                if not report['accepted']:raise TrackingLost('registration_'+report['reason'])
            else:advance(48);report,*_=observe()
        phase='lift'
        lift_height=.16
        if a.adaptive_lift_height:
            from motion.lift_screen import select_lift
            # Lift the holder first while the observer keeps its verified pose.
            # Coupling both arms during this short vertical transfer can create
            # an avoidable inter-arm collision; the observer moves only after
            # the held pose has been registered at the new height.
            # During the short lift the observer is deliberately held fixed
            # to avoid coupling two arms through a narrow collision corridor.
            # A wrist camera then has a finite vertical image margin.  The
            # old kinematic-only screen could select 12--16 cm even though
            # the held object left that margin before the next verified
            # observation.  Keep this conservative 8 cm bound until a
            # camera-coupled lift has passed an explicit frustum preflight.
            lift=select_lift(ik,safety,roots,[q(0),q(1)],hand(0),tracker.pose[:3,3],
                camera.data.pos_w[0].detach().cpu().numpy(),rotation,moving_observer=False,
                max_height_m=.08 if a.setup=='moving_observer' else None)
            lift['observer_coupled_during_lift']=False
            lift['camera_visibility_bound_m']=.08 if a.setup=='moving_observer' else None
            events.append(dict(step=step,action='measured_lift_screening',**lift));lift_height=lift['height_m']
        move_held(tracker.pose[:3,3]+np.array([0,0,lift_height]),rotation,
                  move_observer_with_object=False)
        checks=[]
        for _ in range(3):
            advance(48);report,*_=observe();opening=float(left.data.joint_pos[0,finger_ids[0]].sum())
            checks.append(report['lift_m']>.055 and opening>.003)
        grasp_success=all(checks)
        if not grasp_success:raise RuntimeError('measured_grasp_verification_failed')
        if online and review_due(a.reconstruction_schedule,0,a.views,a.initial_sweep_views):
            feedback,evidence_action=online.update_for_action(records,step,sim_base.args_cli.object,
                same_evidence_edit_budget=a.same_evidence_edit_budget)
            if evidence_action=='stop':raise RuntimeError('model_edit_or_review_unresolved_no_new_view_authorized')
        anchor_rotation=hand(0)[:3,:3].copy();offset=(tracker.pose[:3,3]-hand(0)[:3,3])@anchor_rotation
        from motion.inspection_sweep import InspectionSweep
        sweep=InspectionSweep(records,a.sweep_step_deg) if a.view_policy=='ordered' else None
        def save_sweep_status():
            summary=sweep.status(records) if sweep else None
            if summary is not None:(out/'inspection_sweep.json').write_text(json.dumps(summary,indent=2))
            return summary
        save_sweep_status()
        selected_views=[]
        rejected_views=[];acquired_views=0;stalled_state=None;stalled_failures=0
        actions=[]
        from motion.inspection_candidates import inspection_candidates,angular_novelty,observer_offset,repeated_observer_failure,inspection_staging_decision,inspection_focus,inspection_attempt_limit,predicted_view_direction,inspection_height_candidates
        from motion.observer_detour import ObserverRouteUnavailable
        from motion.view_evidence import rear_view_summary,history as view_history
        # Reserve a distinct overlapping alternative after physical recovery;
        # otherwise a failure on the last scheduled motion can recover and
        # immediately terminate without attempting the remaining view goal.
        inspection_catalog=inspection_candidates(a.extended_views,a.low_observer_views,a.close_observer_views)
        if a.inspection_height_search:
            inspection_catalog=inspection_height_candidates(inspection_catalog,float(tracker.pose[2,3]))
        catalog_size=9 if a.view_policy=='legacy' and not agent else len(inspection_catalog)
        attempt_limit=inspection_attempt_limit(a.views,a.max_tracking_recoveries,catalog_size,a.max_inspection_attempts)
        events.append(dict(step=step,action='inspection_attempt_budget',limit=attempt_limit,
            catalog_size=catalog_size,requested_views=a.views,tracking_recovery_budget=a.max_tracking_recoveries))
        for index in range(attempt_limit):
            if evidence_action=='finish':break
            if acquired_views>=a.views:break
            phase=f'observe_{index}'
            inspection_motion_start_step=step
            # Both holders may turn. A also moves the object closer to its fixed camera.
            tilt=[0,20,-20,35,-35,0][index%6]
            yaw_deg=[0,0,0,25,-25,55][index%6]
            roll_deg=0
            observer_azimuth=[-20,20,-45,45,-70,70][index%6]
            if index==8:tilt,yaw_deg,observer_azimuth=10,15,0
            observer_displacement=observer_offset(dict(observer_azimuth_deg=observer_azimuth))
            if agent or a.view_policy!='legacy':
                options=[];screening=[];edit_candidates=[]
                for candidate in inspection_catalog:
                    option=dict(candidate)
                    if option['candidate_id'] in selected_views:continue
                    focus_goal=inspection_focus(tracker.pose[:3,3],a.adaptive_lift_height)
                    if 'inspection_height_m' in option:focus_goal[2]=option['inspection_height_m']
                    prior_failure=repeated_observer_failure(focus_goal+observer_offset(option),hand(0),rejected_views) if a.setup=='moving_observer' else None
                    if prior_failure is not None:
                        screening.append(dict(candidate_id=option['candidate_id'],rejected='repeated_failed_observer_leg',previous_phase=prior_failure));continue
                    target_rotation=Rotation.from_euler('z',option['yaw_deg'],degrees=True).as_matrix()@Rotation.from_euler('y',option['tilt_deg'],degrees=True).as_matrix()@Rotation.from_euler('x',option.get('roll_deg',0),degrees=True).as_matrix()@anchor_rotation
                    local_offset=hand(0)[:3,:3].T@(tracker.pose[:3,3]-hand(0)[:3,3])
                    eye_goal=focus_goal+observer_offset(option) if a.setup=='moving_observer' else camera.data.pos_w[0].detach().cpu().numpy()
                    try:
                        qleft=ik.solve_hand(q(0),focus_goal-target_rotation@local_offset,target_rotation,*roots[0])
                        qright=ik.solve(q(1),eye_goal,focus_goal,*roots[1])['joints'] if a.setup=='moving_observer' else initial_right
                        endpoint=safety.check(qleft,qright)
                        if held_route_rejection(endpoint):raise ValueError('endpoint_clearance:'+held_route_rejection(endpoint))
                    except ValueError as error:
                        screening.append(dict(candidate_id=option['candidate_id'],rejected=str(error)));continue
                    predicted_rotation=target_rotation@hand(0)[:3,:3].T@tracker.pose[:3,:3]
                    novelty=angular_novelty(eye_goal,predicted_rotation,records,focus_goal)
                    option.update(predicted_angular_novelty_deg=novelty,estimated_joint_distance_rad=float(np.linalg.norm(qleft-q(0))+np.linalg.norm(qright-q(1))))
                    option.update(predicted_view_direction(eye_goal,predicted_rotation,focus_goal))
                    options.append(option)
                    if a.experimental_local_c2 and online and online.history:
                        from motion.wrist_camera import look_rotation
                        optical_rotation=look_rotation(eye_goal,focus_goal) if a.setup=='moving_observer' else Rotation.from_quat(camera.data.quat_w_ros[0].detach().cpu().numpy()[[1,2,3,0]]).as_matrix()
                        relative=np.eye(4)
                        relative[:3,:3]=predicted_rotation.T@optical_rotation
                        relative[:3,3]=(eye_goal-focus_goal)@predicted_rotation
                        # Approximate direct sequential holder/observer moves,
                        # using the executor's step rule; detours may cost more.
                        duration=sum(max(80,int(np.max(abs(goal-current))/.008)+70)*dt
                            for goal,current in ((qleft,q(0)),(qright,q(1))))
                        edit_candidates.append(dict(candidate_id=option['candidate_id'],camera_pose_object=relative.tolist(),
                            intrinsics=records[-1]['intrinsics'],image_size_wh=[a.width,a.height],predicted_direct_motion_seconds=duration))
                events.append(dict(step=step,action='view_endpoint_screening',available=len(options),rejected=screening,GT_read=False,
                    scope='Necessary endpoint check only; each executed path still undergoes collision and measured registration checks'))
                sweep_summary=save_sweep_status()
                if sweep:
                    options,sweep_summary=sweep.offer(options,records)
                    (out/'inspection_sweep.json').write_text(json.dumps(sweep_summary,indent=2))
                if agent and online:
                    review_option=review_candidate(online.modeled_records,records,acquired_views,
                        online.max_rounds-online.round,
                        initial_sweep_views=a.initial_sweep_views if a.reconstruction_schedule=='after_sweep' and not a.allow_early_first_review else 0,
                        acquisition_blocked=not options)
                    if review_option is not None and (not sweep or online.modeled_records or
                            sweep_summary['direction_plan_complete'] or not options):options.append(review_option)
                local_edit_report=None
                if a.experimental_local_c2 and online and online.history:
                    from policy.online_edit_views import rank_online_local_edits,attach_edit_scores
                    local_edit_report=rank_online_local_edits(out/online.history[-1]['model_dir'],records,edit_candidates)
                    options=attach_edit_scores(options,local_edit_report)
                    with (out/'local_edit_view_rankings.jsonl').open('a') as stream:
                        stream.write(json.dumps(dict(step=step,model_round=online.round,**local_edit_report))+'\n')
                if not options:raise RuntimeError('no_feasible_inspection_endpoint_or_new_evidence')
                if agent:choice=agent.choose_action(dict(phase='active_inspection',sensor_protocol=protocol.manifest(),
                    acquired_records=len(records),previous_actions=selected_views,reconstruction_feedback=feedback,
                    completed_views=acquired_views,model_rounds=online.round if online else None,
                    first_review_policy=dict(initial_sweep_views=a.initial_sweep_views,
                        allow_early_first_review=a.allow_early_first_review,
                        initial_review_pending=bool(online and not online.modeled_records),
                        review_currently_offered=any(o.get('action')=='review_asset' for o in options)),
                    registered_view_history=view_history(records),initial_opposite_side_summary=rear_view_summary(records),
                    ordered_sweep=sweep_summary,
                    appearance_acquisition_note='Camera direction and object orientation relative to world up are separate. Repeated dark or occluded texture may require a different feasible holder orientation, not just moving the camera around the same downward-facing surface. World up is a gravity reference, not measured light direction or albedo. Use current RGB to diagnose the need; all physical and registration checks remain required.',
                    rejected_views=rejected_views,
                    experimental_local_edit_information=local_edit_report,
                    goal='Choose exactly one CURRENT offered candidate. review_asset is legal only when offered; the declared first-review acquisition floor must otherwise be respected. Once review is offered, choose whether new side evidence warrants review or an overlapping feasible acquisition is more useful. A review can request edits or more evidence and cannot certify itself. For acquisition, use object-frame directions and history to distinguish new coverage from repeated close views. Initial -Z is an exploration direction, not a semantic back label or coverage certificate. Seek reachable overlapping bridges. Proposed motions are checked locally before execution.'),
                    options,[Path(records[-1]['rgb'])])
                elif a.view_policy in ('fixed','ordered'):choice=options[0]
                else:choice=max(options,key=lambda o:o['predicted_angular_novelty_deg']/(1+o['estimated_joint_distance_rad']))
                events.append(dict(step=step,agent_action=choice if agent else None,local_view_action=choice if not agent else None))
                if choice.get('action')=='review_asset':
                    actions.append(dict(tool='review_asset',step=step,acquired_views=acquired_views,
                        new_registered_observations=choice['new_registered_observations']))
                    (out/'actions.json').write_text(json.dumps(actions,indent=2))
                    feedback,evidence_action=online.update_for_action(records,step,sim_base.args_cli.object,
                        same_evidence_edit_budget=a.same_evidence_edit_budget)
                    if evidence_action=='stop':raise RuntimeError('model_edit_or_review_unresolved_no_new_view_authorized')
                    continue
                selected_views.append(choice['candidate_id'])
                tilt=choice['tilt_deg'];yaw_deg=choice['yaw_deg'];observer_azimuth=choice['observer_azimuth_deg']
                roll_deg=choice.get('roll_deg',0)
                observer_displacement=observer_offset(choice)
            rot=Rotation.from_euler('z',yaw_deg,degrees=True).as_matrix()@Rotation.from_euler('y',tilt,degrees=True).as_matrix()@Rotation.from_euler('x',roll_deg,degrees=True).as_matrix()@anchor_rotation
            focus=inspection_focus(tracker.pose[:3,3],a.adaptive_lift_height)
            if a.inspection_height_search and (agent or a.view_policy!='legacy'):
                focus[2]=choice['inspection_height_m']
            motion_stage='holder'
            observer_goal=None
            holder_already_moved=False
            try:
                if a.setup=='moving_observer':
                    # Low endpoints may need a raised center; other observer
                    # goals can be directly clear. Do not force all alternatives
                    # through one height change at a wrist-limit state.
                    motion_stage='staging'
                    staging=inspection_staging_decision(ik,safety,roots,[q(0),q(1)],tracker.pose[:3,3],focus,observer_displacement)
                    if a.inspection_height_search and abs(focus[2]-tracker.pose[2,3])>.005:
                        staging.update(required=True,height_search_requested_m=float(focus[2]),
                            original_staging_reason=staging['reason'],reason='selected_measured_height_alternative')
                    events.append(dict(step=step,action='inspection_staging_decision',**staging))
                    if staging['required']:
                        try:
                            move_held(focus,hand(0)[:3,:3].copy())
                        except ValueError as error:
                            if not a.inspection_order_recovery:raise
                            # Raising at the old wrist orientation can be
                            # blocked although the selected final turn is
                            # reachable. Preflight a coordinated alternative
                            # from the CURRENT measured state; a preceding
                            # staging substep may already have executed.
                            from motion.inspection_sequence import plan_inspection_sequence
                            try:
                                alternate=plan_inspection_sequence(ik,safety,roots,q(0),q(1),hand(0),
                                    camera.data.pos_w[0].detach().cpu().numpy(),tracker.pose[:3,3],
                                    focus,rot,observer_displacement,coordinated=True)
                                events.append(dict(step=step,action='inspection_staging_recovery_preflight',
                                    original_rejection=str(error),**alternate))
                                motion_stage='coordinated'
                                execute_coordinated_inspection(alternate)
                                holder_already_moved=True
                            except ValueError as recovery_error:
                                # A height-only staging move can be rejected
                                # at a wrist limit even though the observer
                                # can move around the *currently verified*
                                # held pose. Do not retry that same blocked
                                # subgoal. Keep the measured holder pose and
                                # request an observer-only bridge; the actual
                                # RGB-D registration remains the acceptance
                                # gate for this fallback.
                                events.append(dict(step=step,action='inspection_observer_only_fallback',
                                    original_rejection=str(error),coordinated_rejection=str(recovery_error),
                                    requested_height_m=float(focus[2]),executed_height_m=float(tracker.pose[2,3]),
                                    GT_read=False))
                                focus=tracker.pose[:3,3].copy()
                                rot=hand(0)[:3,:3].copy()
                                holder_already_moved=True
                    motion_stage='observer'
                    current_focus=tracker.pose[:3,3]
                    eye=current_focus+observer_displacement
                    observer_goal=eye.copy()
                    try:
                        move_observer(eye)
                    except ObserverRouteUnavailable:
                        if not a.inspection_order_recovery:raise
                        # Endpoints were screened at the FUTURE holder pose.
                        # The old holder can still block the observer-first leg.
                        # This exception comes from complete route preflight,
                        # before observer motion; try a fully checked reverse order.
                        from motion.inspection_sequence import plan_inspection_sequence
                        arguments=(ik,safety,roots,q(0),q(1),hand(0),
                            camera.data.pos_w[0].detach().cpu().numpy(),tracker.pose[:3,3],focus,rot,observer_displacement)
                        try:alternate=plan_inspection_sequence(*arguments)
                        except ValueError as error:
                            events.append(dict(step=step,action='holder_first_preflight_rejected',reason=str(error)))
                            alternate=plan_inspection_sequence(*arguments,coordinated=True)
                        events.append(dict(step=step,action='inspection_order_preflight',**alternate))
                        if alternate['order']=='coordinated':
                            motion_stage='coordinated'
                            execute_coordinated_inspection(alternate)
                            holder_already_moved=True
                        else:
                            motion_stage='holder';move_held(focus,rot);holder_already_moved=True
                            motion_stage='observer';observer_goal=tracker.pose[:3,3]+observer_displacement
                            move_observer(observer_goal)
                motion_stage='holder'
                if not holder_already_moved:move_held(focus,rot)
                advance(48);observe()
                acquired_views+=1
                actions.append(dict(tool='reorientation_finished',step=step,tilt_deg=tilt,holding_yaw_deg=yaw_deg,
                    holding_roll_deg=roll_deg,observer_offset_m=observer_displacement.tolist()))
                (out/'actions.json').write_text(json.dumps(actions,indent=2))
                sweep_summary=save_sweep_status()
                if online and review_due(a.reconstruction_schedule,acquired_views,a.views,a.initial_sweep_views) and (
                        not sweep or online.modeled_records or sweep_summary['direction_plan_complete']):
                    feedback,evidence_action=online.update_for_action(records,step,sim_base.args_cli.object,
                        same_evidence_edit_budget=a.same_evidence_edit_budget)
                    if evidence_action=='stop':raise RuntimeError('model_edit_or_review_unresolved_no_new_view_authorized')
            except (ValueError,TrackingLost,JointTargetNotReached) as error:
                rejection=dict(step=step,phase=phase,rejected_subgoal=str(error),
                               prior_subgoals_may_have_executed=True,motion_stage=motion_stage,
                               observer_goal_world=observer_goal.tolist() if observer_goal is not None else None,
                               holder_pose_after_failure=hand(0).tolist())
                events.append(rejection);rejected_views.append(rejection)
                if isinstance(error,JointTargetNotReached):
                    hold_after_missed_target()
                elif isinstance(error,TrackingLost):
                    recover_tracking(cause=str(error))
                progress=(step,len(records))
                stalled_failures=stalled_failures+1 if progress==stalled_state else 1
                stalled_state=progress
                if stalled_failures>=3:
                    events.append(dict(step=step,action='stop_stagnant_inspection',
                        consecutive_rejections=stalled_failures,accepted_records=len(records),
                        reason='Three rejected motions without a physics step or new accepted observation; preserve evidence for one pending review, never declare capture complete.'))
                    break
                continue
        if online and evidence_action!='finish' and pending_measurements(online.modeled_records,records,[]):
            feedback,evidence_action=online.update_for_action(records,step,sim_base.args_cli.object,
                same_evidence_edit_budget=a.same_evidence_edit_budget)
            if evidence_action=='stop':raise RuntimeError('model_edit_or_review_unresolved_no_new_view_authorized')
        sweep_summary=save_sweep_status()
        if sweep_summary and not sweep_summary['direction_plan_complete']:
            raise RuntimeError('inspection_angular_coverage_incomplete:'+str(sweep_summary['missing_target_indices']))
        unresolved=inspection_failure(acquired_views,a.views,reconstruction_enabled=bool(online),evidence_action=evidence_action)
        if unresolved:raise RuntimeError(unresolved)
        phase='finished'
    except KeyboardInterrupt:
        abort='administratively_interrupted'
    except Exception as error:
        abort=str(error)
        import traceback
        (out/'failure_trace.txt').write_text(traceback.format_exc())
    finally:
        writer.close()
        (out/'observations.jsonl').write_text(''.join(json.dumps(r)+'\n' for r in records))
        (out/'events.json').write_text(json.dumps(events,indent=2))
        (out/'robot_audit.json').write_text(json.dumps(audits,indent=2))
        # A later same-evidence edit can raise before tuple assignment returns.
        # Retain the last completed review, while keeping the episode failed.
        if online and online.feedback is not None:feedback=online.feedback
        result=dict(manifest,episode_status='completed' if abort is None else 'interrupted' if abort=='administratively_interrupted' else 'failed',failure_reason=abort,
                    grasp_success=grasp_success,accepted_observations=len(records),physics_steps=step,
                    simulated_seconds=step*dt,wall_seconds=time.monotonic()-started,
                    object=sim_base.args_cli.object,object_scale=sim_base.args_cli.object_scale,
                    asset=sim_base.custom_asset,full_asset_accepted=False,LLM_agent_test=bool(agent or online),
                    action_API_calls=agent.calls if agent else 0,model_rounds=online.round if online else 0,
                    tracking_recovery_attempts=tracking_recoveries,
                    reconstruction_feedback=feedback)
        result['final_evidence_action']=evidence_action
        result['model_review_finished']=bool(online and evidence_action=='finish')
        result['completion_basis']=(('model_review' if online else 'acquisition_quota') if abort is None
                                    else 'administrative_stop' if abort=='administratively_interrupted' else 'failed')
        if agent or online:result.pop('API_calls',None)  # Modeling requests are paid even with a local action policy.
        (out/'metadata.json').write_text(json.dumps(result,indent=2))
        print(json.dumps(result),flush=True)
    return 0 if abort is None else 2


if __name__ == '__main__':
    import os,threading
    code=2
    try:code=main()
    except Exception as error:
        import traceback
        (out/'startup_failure.txt').write_text(traceback.format_exc())
        (out/'metadata.json').write_text(json.dumps(dict(episode_status='failed',failure_reason='startup_'+type(error).__name__,API_calls=0),indent=2))
        print(traceback.format_exc(),flush=True)
    finally:
        watchdog=threading.Timer(15,lambda:os._exit(code));watchdog.daemon=True;watchdog.start()
        sim_base.simulation_app.close(wait_for_replicator=False,skip_cleanup=True)
    raise SystemExit(code)
