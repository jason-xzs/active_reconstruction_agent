"""Explicit simulator initialization for acquisition-only experiments.

No current object pose is read and no action is selected here. The fixture comes
from an already executed Codex grasp, and its object pose never enters policy.
"""
import hashlib,json,shutil
from pathlib import Path
import numpy as np
import torch
from scipy.spatial.transform import Rotation


def initialize_fixture(path,scene,robots,entities,fingers,object_name,out):
    path=Path(path);data=json.loads(path.read_text())
    if data['protocol'] not in ('matched_post_grasp_acquisition_v1','matched_post_grasp_acquisition_v2') or data['object_name']!=object_name or not data['source_grasp_verified']:
        raise ValueError('Incompatible acquisition initialization')
    for filename,expected in data['seed_file_sha256'].items():
        if hashlib.sha256(Path(filename).read_bytes()).hexdigest()!=expected:raise ValueError('Shared seed data changed')
    commands=[];openings=[]
    for name,robot,entity,ids in zip(('left','right'),robots,entities,fingers):
        q=robot.data.default_joint_pos.clone();q[:,entity.joint_ids]=torch.as_tensor(data['robot_state'][name+'_joints_rad'],device=q.device)
        q[:,ids]=data['robot_state'][name+'_gripper_opening_m']/2
        velocity=torch.zeros_like(q);target=q.clone()
        if data['protocol']=='matched_post_grasp_acquisition_v2':
            velocity[:,entity.joint_ids]=torch.as_tensor(data['robot_state'][name+'_joint_velocities_rad_s'],device=q.device)
            velocity[:,ids]=torch.as_tensor(data['robot_state'][name+'_finger_velocities_m_s'],device=q.device)
            target[:,entity.joint_ids]=torch.as_tensor(data['robot_state'][name+'_joint_targets_rad'],device=q.device)
        target[:,ids]=data['gripper_commands'][name]/2
        robot.write_joint_state_to_sim(q,velocity);robot.set_joint_position_target(target)
        commands.append(target[:,entity.joint_ids].clone());openings.append(data['gripper_commands'][name])
    t=np.asarray(data['initial_T_world_object']);xyzw=Rotation.from_matrix(t[:3,:3]).as_quat()
    body=scene['object'];pose=torch.tensor([[*t[:3,3],xyzw[3],*xyzw[:3]]],dtype=torch.float32,device=robots[0].device)
    body.write_root_pose_to_sim(pose);body.write_root_velocity_to_sim(torch.as_tensor([data.get('initial_root_velocity_world',[0.]*6)],device=pose.device,dtype=pose.dtype))
    proof=dict(protocol=data['protocol'],fixture_sha256=hashlib.sha256(path.read_bytes()).hexdigest(),source_episode=data['source_episode'],
        source_step=data['source_step'],artifact_role='acquisition_only_continuation',new_grasp_executed=False,
        scope=data['scope'],zero_velocity_initialization=data['protocol'].endswith('_v1'),
        recorded_actuator_targets_restored=data['protocol'].endswith('_v2'),contact_solver_cache_restored=False)
    (out/'acquisition_initialization.json').write_text(json.dumps(proof,indent=2))
    return data,commands,openings


def install_seed_observations(data,workspace,out,evaluation):
    """Copy real prefix captures; no new measurement or pose is fabricated."""
    records=[]
    for i,original in enumerate(data['seed_records']):
        if original.get('mask_source')!='agent_RGB_prompts_SAM2':
            raise ValueError('Seed fixture lacks verified original mask provenance; regenerate it from source capture results')
        row={k:v for k,v in original.items() if k in ['rgb','depth_npy','mask_npy','mask_source','intrinsics','intrinsics_source','source_camera','camera_purpose']}
        for key,suffix in [('rgb','.png'),('depth_npy','_depth.npy'),('mask_npy','_mask.npy')]:
            dest=out/'sensor_views'/('seed_'+row['source_camera']+suffix);shutil.copy2(row[key],dest);row[key]=str(dest)
        row.update(id=i,camera_purpose='reconstruction');records.append(row)
        gauge=next(r for r in data['seed_gauges'] if r['capture_key']==original['rgb'])
        with (evaluation.directory/'capture_gauges.jsonl').open('a') as stream:
            stream.write(json.dumps(dict(gauge,view_id=i,capture_key=row['rgb'],seed_from_previous_episode=True))+'\n')
    shutil.copy2(data['canonical_reference'],evaluation.directory/'canonical_reference.ply')
    workspace.records=records
    (workspace.root/'inputs.json').write_text(json.dumps(dict(camera_extrinsics='unknown',records=records),indent=2))
    (workspace.root/'capture_00.json').write_text(json.dumps(dict(views=records,source='Real shared prefix captures; NOT newly captured in this continuation',source_episode=data['source_episode']),indent=2))
    return records
