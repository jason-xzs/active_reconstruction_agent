"""Rigid wrist mount and actual tool poses; no independent camera look-at servo."""
from __future__ import annotations
import math
import numpy as np
from scipy.spatial.transform import Rotation, Slerp

# ROS optical +Z equals panda_hand +Z, i.e. the gripper approach direction.
MOUNT_POSITION = np.array([0.055, 0.0, 0.0])
MOUNT_QUAT_WXYZ = np.array([1.0, 0.0, 0.0, 0.0])
MIN_STANDOFF = .22
MAX_STANDOFF = .42


def camera_focus(state, fallback=None):
    """Aim at the estimated object origin, not the top grasping surface.

    The top surface can be far above the centre of a tall object. A finite
    surface prior is allowed only while object initialization is unavailable.
    This function selects an aiming prior; it never certifies held registration
    or authorizes a reconstruction measurement.
    """
    for value in (state.get('object_center_xyz'), state.get('surface_center_xyz'), fallback):
        if value is None:
            continue
        point = np.asarray(value, dtype=float)
        if point.shape == (3,) and np.isfinite(point).all():
            return point.copy()
    raise ValueError('No finite measured camera focus or initialization prior')


def matrix_from_wxyz(q):
    return Rotation.from_quat(np.asarray(q)[[1,2,3,0]]).as_matrix()


def quaternion_wxyz(matrix):
    q=Rotation.from_matrix(matrix).as_quat()
    return q[[3,0,1,2]]


def camera_from_hand(position, quaternion):
    r=matrix_from_wxyz(quaternion)
    return np.asarray(position)+r@MOUNT_POSITION,r


def look_rotation(eye, focus):
    z=np.asarray(focus)-np.asarray(eye);z=z/np.linalg.norm(z)
    up=np.array([0.,0.,1.])
    if abs(z@up)>.98:up=np.array([0.,1.,0.])
    x=np.cross(z,up);x/=np.linalg.norm(x)
    y=np.cross(z,x)
    return np.column_stack((x,y,z))


def orbit_pose(focus, azimuth_deg, elevation_deg, distance_m):
    if not (-110<=azimuth_deg<=110 and -35<=elevation_deg<=65 and MIN_STANDOFF<=distance_m<=MAX_STANDOFF):
        raise ValueError('Requested optical orbit exceeds angle/distance bounds')
    a,e=np.radians([azimuth_deg,elevation_deg]);d=np.array([math.cos(e)*math.cos(a),math.cos(e)*math.sin(a),math.sin(e)])
    eye=np.asarray(focus)+distance_m*d;r=look_rotation(eye,focus);hand=eye-r@MOUNT_POSITION
    if not (-.18<=hand[0]<=.56 and abs(hand[1])<=.42 and .85<=hand[2]<=1.48):
        raise ValueError('Required hand pose outside the reachable observation workspace')
    return hand,quaternion_wxyz(r),eye


def interpolate_pose(position, quaternion, goal_position, goal_quaternion, max_position_step=.001, max_angle_step=.003):
    """Move both tool position and orientation slowly; camera itself stays fixed."""
    delta=np.asarray(goal_position)-position;dist=np.linalg.norm(delta)
    p=np.asarray(position)+delta*min(1.,max_position_step/max(dist,1e-9))
    a=Rotation.from_quat(np.asarray(quaternion)[[1,2,3,0]])
    b=Rotation.from_quat(np.asarray(goal_quaternion)[[1,2,3,0]])
    angle=(a.inv()*b).magnitude();f=min(1.,max_angle_step/max(angle,1e-9))
    q=Slerp([0,1],Rotation.concatenate([a,b]))([f]).as_quat()[0]
    return p,q[[3,0,1,2]]


def pointing_error_degrees(eye, rotation, focus):
    d=np.asarray(focus)-eye;d/=max(np.linalg.norm(d),1e-9)
    return math.degrees(math.acos(float(np.clip(rotation[:,2]@d,-1,1))))
