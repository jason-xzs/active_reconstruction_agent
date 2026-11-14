"""Preflight holder-first inspection when observer-first is obstructed."""
import numpy as np
from scipy.spatial.transform import Rotation,Slerp
from motion.dual_arm_safety import held_route_rejection
from motion.observer_detour import plan_observer_detour


def plan_inspection_sequence(ik,safety,roots,left,right,hand,eye,focus,focus_goal,rotation_goal,observer_offset,*,coordinated=False):
    left,right=np.asarray(left,float).copy(),np.asarray(right,float).copy()
    hand,eye,focus,focus_goal,rotation_goal,observer_offset=map(lambda x:np.asarray(x,float),
        (hand,eye,focus,focus_goal,rotation_goal,observer_offset))
    local_offset=hand[:3,:3].T@(focus-hand[:3,3]);eye_offset=eye-focus
    angle=(Rotation.from_matrix(rotation_goal)*Rotation.from_matrix(hand[:3,:3]).inv()).magnitude()
    count=max(1,int(np.ceil(np.linalg.norm(focus_goal-focus)/.01)),int(np.ceil(angle/np.radians(5))))
    if coordinated:count=max(count,int(np.ceil(np.linalg.norm(focus_goal+observer_offset-eye)/.015)))
    rotations=Slerp([0,1],Rotation.from_matrix(np.stack([hand[:3,:3],rotation_goal])))
    samples=0;minimum=float('inf');joint_waypoints=[]
    for fraction in np.linspace(0,1,count+1)[1:]:
        center=focus+fraction*(focus_goal-focus);rotation=rotations(fraction).as_matrix()
        next_left=ik.solve_hand(left,center-rotation@local_offset,rotation,*roots[0])
        offset=(1-fraction)*eye_offset+fraction*observer_offset if coordinated else eye_offset
        next_right=ik.solve(right,center+offset,center,*roots[1])['joints']
        n=max(2,int(max(np.max(abs(next_left-left)),np.max(abs(next_right-right)))/.025)+1)
        for alpha in np.linspace(0,1,n):
            check=safety.check(left+alpha*(next_left-left),right+alpha*(next_right-right));samples+=1
            minimum=min(minimum,check['inter_arm_clearance_m'])
            reason=held_route_rejection(check)
            if reason:raise ValueError('holder_first_'+reason)
        left,right=next_left,next_right
        joint_waypoints.append([left.tolist(),right.tolist()])
    observer=plan_observer_detour(ik,safety,roots,left,right,focus_goal+(observer_offset if coordinated else eye_offset),
        focus_goal+observer_offset,focus_goal,expanded=True)
    return dict(order='coordinated' if coordinated else 'holder_then_observer',holder_path_samples=samples,
        holder_substeps=count,minimum_holder_path_inter_arm_clearance_m=minimum,
        observer_route=observer,joint_waypoints=joint_waypoints,GT_read=False,
        scope='Necessary kinematic preflight with measured current hand/focus and unchanged clearance gates. Runtime repeats visibility, collision, joint tracking and RGB-D registration checks; no physical success implied.')
