"""Checked contact-held turns with a calibrated observer; legacy retreat ablation."""
import numpy as np
from scipy.spatial.transform import Rotation
from motion.wrist_camera import quaternion_wxyz
from motion.observer_motion import observer_path,PARKED


def observation_motion_expired(step, view_started, stage_started, holding, limit):
    """Watchdog for a stalled stage; the simulator also bounds total steps.

    Long, checked reorientations contain multiple independently registered
    waypoints. Progress through them must not consume a one-waypoint timeout.
    Callers may reset stage_started only after a verified waypoint, never on
    an unverified motion command or on registration loss.
    """
    start=stage_started if holding else view_started
    if limit<=0 or start>step:raise ValueError('Invalid observation motion deadline')
    return step-start>limit


def plan_registered_observation(safety,left,right,focus,offset,camera,request):
    """Execute a scored optical request from current measured joints."""
    from motion.wrist_camera import orbit_pose,camera_from_hand
    from motion.observer_motion import plan_camera
    _,_,eye=orbit_pose(focus,request['azimuth_deg'],request['elevation_deg'],request['distance_m'])
    _,route,report=plan_camera(safety.ik,safety,left,right,eye,focus,offset,max_iterations=0,camera=camera)
    result=[];previous=right
    for q in route:
        hand=safety.ik.link_transforms(q,*safety.roots[1])['panda_hand']
        goal,_=camera_from_hand(hand[:3,3],quaternion_wxyz(hand[:3,:3]))
        result.append({'stage':'model_guided_observation','left':left.copy(),'right':q.copy(),
            'camera_eye_goal':goal,'safety':safety.path(left,previous,left,q,offset),
            'observation':report['target_projection']})
        previous=q
    return result


def required_stereo_baseline(depth,fx,uncertainty=.002,maximum=.16):
    """Baseline for the same conservative one-pixel test used by map growth."""
    from scipy.optimize import brentq
    if not np.isfinite([depth,fx,uncertainty,maximum]).all() or min(depth,fx,uncertainty,maximum)<=0:
        raise ValueError('Invalid stereo baseline inputs')
    def sigma(b):
        other=np.hypot(depth,b)
        return (depth+other)*other/(fx*b)
    if sigma(maximum)>uncertainty:raise ValueError('Required stereo baseline exceeds bounded recovery workspace')
    needed=brentq(lambda b:sigma(b)-uncertainty,1e-6,maximum)
    # Leave room for a second earlier stereo partner, not just one endpoint.
    return min(maximum,needed+.02)


def plan_overlap_baseline(ik,safety,left,right,focus,offset,camera,baseline=None):
    """Hold the object and acquire a calibrated baseline in <=2 cm substeps."""
    from motion.wrist_camera import camera_from_hand
    from motion.observer_motion import joint_path_visibility
    hand=ik.link_transforms(right,*safety.roots[1])['panda_hand']
    eye,_=camera_from_hand(hand[:3,3],quaternion_wxyz(hand[:3,:3]));depth=float(np.linalg.norm(eye-focus))
    fx=min(camera['intrinsics'][:2])
    requested=required_stereo_baseline(depth,fx) if baseline is None else float(baseline)
    if not 0<requested<=.16:raise ValueError('Recovery baseline outside bounded workspace')
    options=[]
    for sign in (1.,-1.):
        route=[];previous=right.copy()
        try:
            for distance in np.linspace(0,requested,int(np.ceil(requested/.02))+1)[1:]:
                solution=ik.solve(previous,eye+sign*distance*hand[:3,0],focus,*safety.roots[1]);goal=solution['joints']
                collision=safety.path(left,previous,left,goal,offset)
                visible=joint_path_visibility(safety,left,previous,left,goal,offset,camera)
                if not collision['safe'] or not visible['accepted']:raise ValueError('Unsafe or unobservable baseline substep')
                other=float(np.hypot(depth,distance));sigma=(depth+other)*other/(fx*distance)
                route.append({'stage':'recovery_overlap_baseline','left':left.copy(),'right':goal.copy(),
                    'safety':collision,'observation':visible,'requested_baseline_m':requested,'baseline_from_start_m':float(distance),
                    'camera_eye_goal':eye+sign*distance*hand[:3,0],
                    'predicted_one_pixel_uncertainty_m':sigma,'baseline_sign':sign})
                previous=goal
        except ValueError:continue
        options.append(route)
    if not options:raise ValueError('No safe visible overlap baseline from recovered pose')
    return min(options,key=lambda route:float(np.max(np.abs(route[-1]['right']-right))))


def plan_reorientation(ik,safety,left_q,right_q,reference_rotation,current_tilt,target_tilt,focus,focus_offset,current_yaw=0.,target_yaw=0.,max_iterations=450,*,camera=None):
    if camera is not None:
        return plan_observed_reorientation(ik,safety,left_q,right_q,reference_rotation,current_tilt,target_tilt,
            focus,focus_offset,current_yaw,target_yaw,camera)
    # Park the empty observer high on its own side before moving the held object.
    parked=PARKED.copy()
    sequence=[];l=left_q.copy();r=right_q.copy()
    def add(label,nl,nr):
        report=safety.path(l,r,nl,nr,focus_offset)
        if not report['safe']:raise ValueError(label+' rejected: '+str(report))
        sequence.append({'stage':label,'left':nl.copy(),'right':nr.copy(),'safety':report})
    route,_=observer_path(safety,l,r,parked,focus_offset,max_iterations=max_iterations)
    for waypoint in route:
        add('observer_retreat',l,waypoint);r=waypoint
    raised=np.asarray(focus).copy();raised[2]=max(raised[2],1.08)
    def orientation(tilt,yaw):
        return Rotation.from_euler('z',yaw,degrees=True).as_matrix()@Rotation.from_euler('y',tilt,degrees=True).as_matrix()@reference_rotation
    current_rotation=orientation(current_tilt,current_yaw)
    # Raise in small Cartesian increments while maintaining orientation.
    for t in np.linspace(.25,1,4):
        point=focus+(raised-focus)*t
        nl=ik.solve_hand(l,point-current_rotation@focus_offset,current_rotation,*safety.roots[0])
        add('raise_held_object',nl,r);l=nl
    count=max(2,int(max(abs(target_tilt-current_tilt),abs(target_yaw-current_yaw))/8)+1)
    for alpha in np.linspace(0,1,count)[1:]:
        rot=orientation(current_tilt+alpha*(target_tilt-current_tilt),current_yaw+alpha*(target_yaw-current_yaw))
        try:nl=ik.solve_hand(l,raised-rot@focus_offset,rot,*safety.roots[0])
        except ValueError:
            raise ValueError(f'holding rotation IK rejected at tilt={current_tilt+alpha*(target_tilt-current_tilt):.1f}, yaw={current_yaw+alpha*(target_yaw-current_yaw):.1f}; reduce coupled tilt or use a checked neutral-tilt yaw transition') from None
        add('turn_held_object',nl,r);l=nl
    pose=ik.link_transforms(l,*safety.roots[0])['panda_hand']
    return sequence,pose[:3,3],quaternion_wxyz(pose[:3,:3])


def plan_observed_reorientation(ik,safety,left,right,reference_rotation,tilt,target_tilt,focus,offset,yaw,target_yaw,camera):
    """Keep the observer with the held object during small checked rotations.

    Large turns are composed of <= 5 degree subgoals. If no continuously
    observable/collision-free motion is found, reject before moving either arm.
    Never silently replace the observed path with a blind retreat/turn.
    """
    from motion.observer_motion import joint_path_visibility
    from motion.wrist_camera import camera_from_hand
    l=np.asarray(left).copy();r=np.asarray(right).copy();sequence=[]
    hand=ik.link_transforms(r,*safety.roots[1])['panda_hand']
    eye,_=camera_from_hand(hand[:3,3],quaternion_wxyz(hand[:3,:3]))
    view_offset=eye-np.asarray(focus)
    raised=np.asarray(focus).copy();raised[2]=max(raised[2],1.08)
    count=max(2,int(np.ceil((abs(target_tilt-tilt)+abs(target_yaw-yaw))/5))+1)
    for alpha in np.linspace(0,1,count)[1:]:
        at=tilt+alpha*(target_tilt-tilt);ay=yaw+alpha*(target_yaw-yaw)
        rotation=Rotation.from_euler('z',ay,degrees=True).as_matrix()@Rotation.from_euler('y',at,degrees=True).as_matrix()@reference_rotation
        point=np.asarray(focus)+(raised-focus)*alpha
        nl=ik.solve_hand(l,point-rotation@offset,rotation,*safety.roots[0])
        solved=ik.solve(r,point+view_offset,point,*safety.roots[1]);nr=solved['joints']
        collision=safety.path(l,r,nl,nr,offset)
        if not collision['safe']:raise ValueError('Observed holding transition collision check failed')
        observation=joint_path_visibility(safety,l,r,nl,nr,offset,camera)
        if not observation['accepted']:raise ValueError('Observed holding transition loses RGB support; acquire an overlapping side view before this turn')
        sequence.append({'stage':'observed_held_turn','left':nl.copy(),'right':nr.copy(),
            'safety':collision,'observation':observation,'holding_tilt_deg':at,'holding_yaw_deg':ay})
        l,r=nl,nr
    pose=ik.link_transforms(l,*safety.roots[0])['panda_hand']
    return sequence,pose[:3,3],quaternion_wxyz(pose[:3,:3])
