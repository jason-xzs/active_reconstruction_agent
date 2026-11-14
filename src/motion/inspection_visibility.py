"""Known robot occlusion along a proposed held-object motion; no target GT."""
import numpy as np
from geometry.robot_visibility import GripperVisibility
from sensing.vision_geometry import transform
from motion.wrist_camera import MOUNT_POSITION


def held_path_visibility(ik,roots,start,goal,support,*,fixed_camera=False):
    """Predict rigidly carried last-frame points over the actual joint segment.

    This is a necessary visibility check. Object slip, self-occlusion and
    registration success are not certified. No predicted point is fused.
    """
    record=support['record'];local=np.asarray(support['points_hand'])
    start=np.asarray(start);goal=np.asarray(goal)
    if len(local)<40:raise ValueError('Insufficient last-frame landmarks for path prediction')
    samples=max(2,int(np.ceil(np.max(abs(goal-start))/.04))+1)
    minimum=len(local)
    for fraction in np.linspace(0,1,samples):
        joints=start+fraction*(goal-start);states=[]
        for arm in range(2):
            links=ik.link_transforms(joints[arm],*roots[arm])
            states.append(dict(arm=('left','right')[arm],hand_pose_world=links['panda_hand'].tolist(),
                finger_positions_m=record['robot_grippers'][arm]['finger_positions_m'],
                arm_link_poses_world={k:v.tolist() for k,v in links.items() if k in {f'panda_link{i}' for i in range(8)}},
                arm_state_source='hypothetical_FK_for_visibility_planning'))
        holder=np.asarray(states[0]['hand_pose_world'])
        points=local@holder[:3,:3].T+holder[:3,3]
        if fixed_camera:
            camera=transform(record['camera_pos_xyz'],record['camera_quat_wxyz'])
        else:
            camera=np.asarray(states[1]['hand_pose_world']).copy()
            camera[:3,3]+=camera[:3,:3]@MOUNT_POSITION
        pc=(points-camera[:3,3])@camera[:3,:3]
        fx,fy,cx,cy=record['intrinsics'];h,w=support['image_shape']
        uv=pc[:,:2]/np.maximum(pc[:,2,None],1e-9)*[fx,fy]+[cx,cy]
        inside=(pc[:,2]>.1)&(uv[:,0]>=1)&(uv[:,0]<w-1)&(uv[:,1]>=1)&(uv[:,1]<h-1)
        clear=GripperVisibility.predicted(states).unoccluded(camera[:3,3],points)
        visible=int((inside&clear).sum());minimum=min(minimum,visible)
        if visible<max(40,int(np.ceil(.2*len(local)))):
            return dict(accepted=False,path_fraction=float(fraction),minimum_visible_landmarks=minimum,
                source_landmarks=len(local),source_step=record['step'],samples_checked=int(round(fraction*(samples-1)))+1,
                reason='known_robot_occlusion_or_frustum_loss',GT_read=False)
    return dict(accepted=True,minimum_visible_landmarks=minimum,source_landmarks=len(local),
        source_step=record['step'],samples_checked=samples,GT_read=False,
        scope='Necessary sampled joint-path visibility only; no target self-visibility, slip or registration certificate')
