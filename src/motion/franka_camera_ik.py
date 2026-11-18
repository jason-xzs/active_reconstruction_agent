"""Bounded camera IK using the Franka URDF shipped with Isaac Sim.

Constrain optical position and forward axis, leaving camera roll free. Holding
an arbitrary world-up roll can drive a 7-DoF wrist into its joint limits.
"""
from pathlib import Path
import os
import xml.etree.ElementTree as ET
import numpy as np
from scipy.optimize import least_squares
from scipy.spatial.transform import Rotation
from motion.wrist_camera import MOUNT_POSITION,matrix_from_wxyz,quaternion_wxyz

URDF=Path(os.environ.get('FRANKA_URDF','/share/personal/xiangzishang/omnisugar/envs/isaac/lib/python3.11/site-packages/isaacsim/exts/isaacsim.robot_motion.motion_generation/motion_policy_configs/franka/lula_franka_gen.urdf'))


class FrankaCameraIK:
    def __init__(self):
        joints={j.find('child').get('link'):j for j in ET.parse(URDF).getroot().findall('joint')}
        chain=[];link='panda_hand'
        while link in joints:
            joint=joints[link];chain.insert(0,joint);link=joint.find('parent').get('link')
        self.chain=[];self.links=[];self.lower=[];self.upper=[]
        for joint in chain:
            origin=joint.find('origin');t=np.eye(4)
            t[:3,3]=np.fromstring(origin.get('xyz','0 0 0'),sep=' ')
            t[:3,:3]=Rotation.from_euler('xyz',np.fromstring(origin.get('rpy','0 0 0'),sep=' ')).as_matrix()
            movable=joint.get('type')=='revolute'
            axis=np.fromstring(joint.find('axis').get('xyz'),sep=' ') if movable else None
            if movable:
                limit=joint.find('limit');self.lower.append(float(limit.get('lower'))+.03);self.upper.append(float(limit.get('upper'))-.03)
            self.chain.append((t,axis))
            self.links.append(joint.find('child').get('link'))
        self.lower=np.array(self.lower);self.upper=np.array(self.upper)

    def hand_pose(self,q):
        t=np.eye(4);i=0
        for origin,axis in self.chain:
            t=t@origin
            if axis is not None:
                motion=np.eye(4);motion[:3,:3]=Rotation.from_rotvec(axis*q[i]).as_matrix();t=t@motion;i+=1
        return t[:3,3],t[:3,:3]

    def link_transforms(self,q,root_position,root_quaternion):
        t=np.eye(4);t[:3,:3]=matrix_from_wxyz(root_quaternion);t[:3,3]=root_position
        poses={'panda_link0':t.copy()};i=0
        for name,(origin,axis) in zip(self.links,self.chain):
            t=t@origin
            if axis is not None:
                motion=np.eye(4);motion[:3,:3]=Rotation.from_rotvec(axis*q[i]).as_matrix();t=t@motion;i+=1
            poses[name]=t.copy()
        return poses

    def optical_kinematics(self,q):
        """Optical pose and exact joint derivatives in the robot base frame."""
        t=np.eye(4);axes=[];origins=[];i=0
        for origin,axis in self.chain:
            t=t@origin
            if axis is not None:
                axes.append(t[:3,:3]@axis);origins.append(t[:3,3].copy())
                motion=np.eye(4);motion[:3,:3]=Rotation.from_rotvec(axis*q[i]).as_matrix()
                t=t@motion;i+=1
        p,r=t[:3,3],t[:3,:3];eye=p+r@MOUNT_POSITION
        axes=np.asarray(axes);origins=np.asarray(origins)
        position_jacobian=np.cross(axes,eye-origins).T
        axis_jacobian=np.cross(axes,r[:,2]).T
        return p,r,eye,position_jacobian,axis_jacobian

    def solve_hand(self,current,position_world,rotation_world,root_position,root_quaternion,*,accept_solution=None):
        root=matrix_from_wxyz(root_quaternion)
        goal_p=root.T@(np.asarray(position_world)-root_position);goal_r=root.T@rotation_world
        current=np.clip(current,self.lower+1e-6,self.upper-1e-6)
        def residual(q):
            p,r=self.hand_pose(q)
            return np.r_[(p-goal_p)*20.,Rotation.from_matrix(goal_r@r.T).as_rotvec()*2.,(q-current)*.003]
        # Current and midpoint seeds can converge to the same wrist-limit
        # branch. Try a bounded, reproducible set of interior robot states.
        # The Cartesian goal is unchanged; there is no target-object lookup.
        seeds=[current,(self.lower+self.upper)/2]
        seeds.extend(np.random.default_rng(7).uniform(self.lower,self.upper,(6,7)))
        best=None;pose_solutions=0
        for seed in seeds:
            result=least_squares(residual,seed,bounds=(self.lower,self.upper),max_nfev=160,
                ftol=1e-9,xtol=1e-9,gtol=1e-9)
            p,r=self.hand_pose(result.x)
            error=float(np.linalg.norm(p-goal_p))
            angle=float(np.degrees(Rotation.from_matrix(goal_r@r.T).magnitude()))
            if best is None or error/.006+angle/3<best[0]/.006+best[1]/3:best=(error,angle)
            if error<=.006 and angle<=3:
                pose_solutions+=1
                if accept_solution is None or accept_solution(result.x):return result.x
        if pose_solutions:
            raise ValueError('Hand IK found pose solutions but none passed the robot path check; choose an intermediate pose or change orientation')
        raise ValueError(f'Hand IK bounded search failed: best position error {best[0]*1000:.1f} mm, orientation error {best[1]:.1f} deg; choose an intermediate pose or change orientation')

    def solve(self,current,eye_world,focus_world,root_position,root_quaternion):
        root=matrix_from_wxyz(root_quaternion);eye=(np.asarray(eye_world)-root_position)@root
        axis=(np.asarray(focus_world)-eye_world)@root;axis/=np.linalg.norm(axis)
        current=np.clip(current,self.lower+1e-6,self.upper-1e-6)
        cached_q=None;cached=None
        def evaluate(q):
            nonlocal cached_q,cached
            if cached_q is None or not np.array_equal(cached_q,q):
                cached=self.optical_kinematics(q);cached_q=q.copy()
            return cached
        def residual(q):
            p,r,camera,_,_=evaluate(q)
            return np.r_[(camera-eye)*20.,(r[:,2]-axis)*2.,(q-current)*.006]
        def jacobian(q):
            _,_,_,position_jacobian,axis_jacobian=evaluate(q)
            return np.vstack((20*position_jacobian,2*axis_jacobian,.006*np.eye(len(q))))
        result=least_squares(residual,current,jac=jacobian,bounds=(self.lower,self.upper),max_nfev=100,ftol=1e-8,xtol=1e-8,gtol=1e-8)
        p,r=self.hand_pose(result.x);camera=p+r@MOUNT_POSITION
        position_error=float(np.linalg.norm(camera-eye))
        angle_error=float(np.degrees(np.arccos(np.clip(r[:,2]@axis,-1,1))))
        if position_error>.008 or angle_error>4:
            raise ValueError('Optical pose unreachable within joint limits')
        return {'joints':result.x,'hand_position':p@root.T+root_position,
            'hand_quaternion':quaternion_wxyz(root@r),'position_error_m':position_error,'axis_error_deg':angle_error,
            'max_joint_change_rad':float(np.max(np.abs(result.x-current)))}
