"""Common inspection actions and geometry-only view novelty; no unseen image/GT."""
import numpy as np
from sensing.vision_geometry import transform


def inspection_attempt_limit(views, recoveries, catalog_size, explicit_limit=None):
    """Bound candidate proposals independently of physical tracking recovery."""
    if explicit_limit is not None and not 1 <= explicit_limit <= 96:
        raise ValueError('Inspection attempt limit must be 1..96')
    return min(catalog_size, 2 * views + recoveries if explicit_limit is None else explicit_limit)


def inspection_focus(measured_focus, preserve_lift_height=False):
    """Keep the screened lift height for both endpoint selection and execution.

    Reimposing the legacy staging height would undo an adaptive lift decision.
    All rotation, camera reach and path checks are still required at this focus.
    """
    focus = np.asarray(measured_focus, dtype=float).copy()
    if not preserve_lift_height:
        focus[2] = max(focus[2], 1.08)
    return focus


def inspection_height_candidates(candidates,anchor_height):
    """Same bounded height alternatives for all view policies; no GT input."""
    if not np.isfinite(anchor_height):raise ValueError('Invalid measured inspection height')
    expanded=[]
    for extra in (0.,.05,.11,.17):
        height=float(anchor_height+extra)
        if height>1.14:continue
        for candidate in candidates:
            suffix='' if extra==0 else f'_h{int(round(extra*1000))}'
            expanded.append(dict(candidate,candidate_id=candidate['candidate_id']+suffix,
                inspection_height_m=height,inspection_height_change_from_anchor_m=extra))
    return expanded


def inspection_staging_decision(ik,safety,roots,joints,focus,goal,offset):
    """Raise only when the direct observer endpoint requires it.

    Endpoint clearance is necessary, not a certificate for the executed path.
    Requiring a fixed-height move for every alternative can trap the observer
    at a joint limit even when another camera endpoint is directly feasible.
    """
    from motion.dual_arm_safety import held_route_rejection
    if np.linalg.norm(np.asarray(goal)-focus)<=.005:
        return dict(required=False,reason='already_at_inspection_center')
    try:
        right=ik.solve(joints[1],np.asarray(focus)+offset,focus,*roots[1])['joints']
        clearance=safety.check(joints[0],right)
        reason=held_route_rejection(clearance)
        return dict(required=reason is not None,reason=reason or 'direct_observer_endpoint_clear',
                    endpoint_clearance=clearance,path_checks_still_required=True)
    except ValueError as error:
        return dict(required=True,reason=str(error),path_checks_still_required=True)


def repeated_observer_failure(eye, holder, rejected):
    """Avoid repeating the same failed camera leg before a different holder turn.

    A changed holder pose invalidates this local memory. This only suppresses
    deterministic retries; it does not prove that a camera goal is unreachable.
    """
    holder = np.asarray(holder)
    for row in reversed(rejected):
        if row.get('motion_stage') != 'observer':
            continue
        previous = np.asarray(row['holder_pose_after_failure'])
        cosine = (np.trace(previous[:3, :3].T @ holder[:3, :3]) - 1) / 2
        if (np.linalg.norm(np.asarray(row['observer_goal_world']) - eye) < .005
                and np.linalg.norm(previous[:3, 3] - holder[:3, 3]) < .01
                and cosine > np.cos(np.radians(3))):
            return row['phase']
    return None

def inspection_candidates(extended=False,low_observer=False,close_observer=False):
    values=[(0,0,-20),(0,0,20),(0,0,-45),(0,0,45),(20,0,-20),(-20,0,20),
            (30,25,45),(-30,-25,-45),(0,55,70),(10,15,0),(0,-20,-10),(0,20,-10)]
    if extended:
        # Same public catalog for all policies. Larger holding turns may reveal
        # the initial table-facing surface; IK/path/registration must still pass.
        values += [(50,0,45),(-50,0,-45),(70,0,20),(-70,0,-20),
                   (85,0,45),(-85,0,-45),(0,85,65),(0,-85,-65),
                   (60,45,65),(-60,-45,-65),(100,0,0),(-100,0,0)]
    result=[dict(candidate_id=f'view_{i}',tool='observe_object',tilt_deg=t,yaw_deg=y,roll_deg=0,observer_azimuth_deg=az)
            for i,(t,y,az) in enumerate(values)]
    if extended:
        # World-Y tilts alone are not a complete holding orientation catalog.
        # A different grasp yaw can make those tilts hit wrist limits while
        # world-X rolls remain reachable. Keep all earlier IDs unchanged.
        for roll,yaw,azimuth in [(50,0,-20),(-50,0,20),(70,0,-20),(-70,0,20),
                                 (90,0,0),(-90,0,0),(110,0,-20),(-110,0,20),
                                 (70,30,45),(-70,-30,-45),(90,-30,-45),(-90,30,45)]:
            result.append(dict(candidate_id=f'view_{len(result)}',tool='observe_object',tilt_deg=0,
                yaw_deg=yaw,roll_deg=roll,observer_azimuth_deg=azimuth))
    if low_observer:
        # Moving only around an upper ring does not reproduce the old observer
        # elevation range. Lower camera directions can reveal the initial back
        # with smaller holder turns. All policies share these extra candidates.
        for tilt in (0,-20,-50):
            for elevation in (-25,0):
                for azimuth in (-45,0,45):
                    result.append(dict(candidate_id=f'view_{len(result)}',tool='observe_object',
                        tilt_deg=tilt,yaw_deg=0,roll_deg=0,observer_azimuth_deg=azimuth,
                        observer_elevation_deg=elevation,observer_distance_m=float(np.hypot(.28,.14))))
    if close_observer:
        # Measured-object-centered closeups, without object-specific landmarks
        # or target geometry. Existing camera range and runtime checks apply.
        for roll in (0,-50,50):
            for elevation in (0,25):
                for azimuth in (-45,0,45):
                    result.append(dict(candidate_id=f'view_{len(result)}',tool='observe_object',
                        tilt_deg=0,yaw_deg=0,roll_deg=roll,observer_azimuth_deg=azimuth,
                        observer_elevation_deg=elevation,observer_distance_m=.23))
    return result


def observer_offset(candidate):
    """The same optical endpoint definition for screening and execution."""
    azimuth=np.radians(candidate['observer_azimuth_deg'])
    if 'observer_elevation_deg' not in candidate:
        return np.array([.28*np.cos(azimuth),.28*np.sin(azimuth),.14])
    elevation=np.radians(candidate['observer_elevation_deg']);distance=float(candidate['observer_distance_m'])
    if not (-35<=candidate['observer_elevation_deg']<=65 and .22<=distance<=.42):
        raise ValueError('Observer proposal outside calibrated inspection range')
    return distance*np.array([np.cos(elevation)*np.cos(azimuth),np.cos(elevation)*np.sin(azimuth),np.sin(elevation)])

def angular_novelty(eye,expected_object_rotation,records,focus):
    direction=expected_object_rotation.T@(np.asarray(eye)-focus)
    direction/=np.linalg.norm(direction)
    previous=[]
    for r in records:
        if r.get('registration_valid') is not True:continue
        local=np.linalg.inv(transform(r['object_pos_xyz'],r['object_quat_wxyz']))@transform(r['camera_pos_xyz'],r['camera_quat_wxyz'])
        previous.append(local[:3,3]/np.linalg.norm(local[:3,3]))
    return float(np.degrees(np.arccos(np.clip(np.max(np.asarray(previous)@direction),-1,1)))) if previous else 180.


def predicted_view_direction(eye,expected_object_rotation,focus):
    """Give the planner the estimated viewing side, not just motor angles."""
    offset=np.asarray(expected_object_rotation).T@(np.asarray(eye)-np.asarray(focus))
    distance=float(np.linalg.norm(offset))
    if not np.isfinite(offset).all() or distance<=1e-6:raise ValueError('Invalid estimated view direction')
    direction=offset/distance
    return dict(camera_direction_object=direction.tolist(),initial_negative_z_cosine=float(-direction[2]),
        estimated_camera_distance_m=distance,
        world_up_direction_object=(np.asarray(expected_object_rotation).T@np.array([0.,0.,1.])).tolist(),
        initial_negative_z_world_up_cosine=float(-np.asarray(expected_object_rotation)[2,2]),
        evidence_scope='Estimated initial observation frame, not semantic front/back. Direction alone does not certify visibility, registration or geometry coverage.')
