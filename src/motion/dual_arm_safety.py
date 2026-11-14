"""Predict and monitor clearance with Isaac's official Franka collision spheres.

Adds conservative finger/camera envelopes and a held-object envelope. Finite
joint-path sampling plus per-step checks is an engineering guard, not a formal
continuous collision certificate or a replacement for physical contact simulation.
"""
import numpy as np
import yaml
from collections import OrderedDict
from motion.franka_camera_ik import FrankaCameraIK,URDF
from motion.wrist_camera import MOUNT_POSITION


def held_route_rejection(check):
    """Checks for inspection above the table, with no contact-approach exception."""
    if check['inter_arm_clearance_m'] < .025 or check['self_clearance_m'] < 0:
        return 'robot_path_clearance_rejected'
    if check['table_clearance_m'] < .008:
        return 'held_path_table_clearance_rejected'
    return None


class DualArmSafety:
    def __init__(self,left_root,right_root,margin=.025,*,camera_arms=(True,True)):
        if len(camera_arms)!=2 or any(type(v) is not bool for v in camera_arms):
            raise ValueError('camera_arms must declare two mounted-camera booleans')
        self.camera_arms=tuple(camera_arms)
        self.ik=FrankaCameraIK();self.roots=(left_root,right_root);self.margin=margin
        self.source=URDF.parent/'rmpflow/robot_descriptor.yaml'
        rows=yaml.safe_load(self.source.read_text())['collision_spheres']
        self.spheres={k:v for row in rows for k,v in row.items()}
        self._local_spheres=[(link,np.array([i['center'] for i in items]),
            np.array([i['radius'] for i in items])) for link,items in self.spheres.items()]
        self._finger_centers=np.array([[0,y,z] for y in (-.05,0,.05) for z in (.08,.105)]+[list(MOUNT_POSITION)])
        self._envelope_cache=OrderedDict()

    def envelopes(self,q,arm,focus_offset=None):
        key=(arm,np.asarray(q,dtype=float).tobytes(),None if focus_offset is None else np.asarray(focus_offset,dtype=float).tobytes(),
            *(np.asarray(x,dtype=float).tobytes() for x in self.roots[arm]))
        if key in self._envelope_cache:
            self._envelope_cache.move_to_end(key)
            c,r,l=self._envelope_cache[key]
            return c.copy(),r.copy(),l.copy()
        poses=self.ik.link_transforms(q,*self.roots[arm]);centers=[];radii=[];labels=[]
        for link,points,sizes in self._local_spheres:
            t=poses[link]
            centers.append(points@t[:3,:3].T+t[:3,3]);radii.append(sizes);labels.extend([link]*len(points))
        hand=poses['panda_hand']
        # Cover the full allowed finger opening, not just the commanded width.
        mounted=self.camera_arms[arm]
        local=self._finger_centers if mounted else self._finger_centers[:6]
        centers.append(local@hand[:3,:3].T+hand[:3,3]);radii.append(np.array([.025]*6+([.035] if mounted else [])))
        labels.extend(['fingers']*6+(['wrist_camera'] if mounted else []))
        # Default preserves legacy two-wrist hardware. Strict single-camera
        # configurations declare which mount is physically present.
        if focus_offset is not None:
            centers.append((hand[:3,:3]@focus_offset+hand[:3,3])[None]);radii.append(np.array([.09]));labels.append('held_object')
        result=(np.concatenate(centers),np.concatenate(radii),labels)
        # Exact state keys only: no rounding or approximate reuse of collision
        # geometry. Return copies because callers may manipulate their arrays.
        self._envelope_cache[key]=result
        if len(self._envelope_cache)>64:self._envelope_cache.popitem(last=False)
        return result[0].copy(),result[1].copy(),labels.copy()

    def check(self,left_q,right_q,focus_offset=None):
        lc,lr,ll=self.envelopes(left_q,0,focus_offset);rc,rr,rl=self.envelopes(right_q,1)
        distance=np.linalg.norm(lc[:,None,:]-rc[None,:,:],axis=-1)-lr[:,None]-rr[None,:]
        pair=np.unravel_index(np.argmin(distance),distance.shape)
        inter=float(distance[pair])
        table=min(float(np.min(c[np.array(labels)!='panda_link0',2]-r[np.array(labels)!='panda_link0']-.75))
                  for c,r,labels in [(lc,lr,ll),(rc,rr,rl)])
        self_checks=[self.self_clearance(c,r,labels) for c,r,labels in [(lc,lr,ll),(rc,rr,rl)]]
        closest_self=min(self_checks,key=lambda item:item['clearance_m'])
        return {'safe':inter>=self.margin and table>=.008 and closest_self['clearance_m']>=.015,
                'inter_arm_clearance_m':inter,'table_clearance_m':table,
                'self_clearance_m':closest_self['clearance_m'],'self_closest_pair':closest_self['pair'],
                'self_collision_scope':'Nonlocal robot link spheres and gripper/camera; links within two chain positions and held-object contact envelope excluded',
                'closest_pair':[ll[pair[0]],rl[pair[1]]]}

    @staticmethod
    def self_clearance(centers,radii,labels):
        # Local neighboring link envelopes overlap by design. Distal fingers
        # versus the shoulder/base are not such an allowed overlap: a swept
        # wrist rotation can collide even when both endpoint poses are safe.
        chain=np.array([int(label[len('panda_link'):]) if label.startswith('panda_link') else 8 for label in labels])
        allowed=np.abs(chain[:,None]-chain[None,:])>2
        robot=np.array([label!='held_object' for label in labels])
        allowed &= robot[:,None]&robot[None,:]
        distance=np.linalg.norm(centers[:,None]-centers[None,:],axis=-1)-radii[:,None]-radii[None,:]
        distance=np.where(allowed,distance,np.inf)
        pair=np.unravel_index(np.argmin(distance),distance.shape)
        return {'clearance_m':float(distance[pair]),'pair':[labels[pair[0]],labels[pair[1]]]}

    def path(self,left_start,right_start,left_goal,right_goal,focus_offset=None):
        delta=max(np.max(np.abs(left_goal-left_start)),np.max(np.abs(right_goal-right_start)))
        steps=max(2,int(np.ceil(delta/.02))+1);worst=None;minimum_self=float('inf')
        for alpha in np.linspace(0,1,steps):
            result=self.check(left_start+(left_goal-left_start)*alpha,right_start+(right_goal-right_start)*alpha,focus_offset)
            minimum_self=min(minimum_self,result['self_clearance_m'])
            if worst is None or result['inter_arm_clearance_m']<worst['inter_arm_clearance_m']:worst=result
            if not result['safe']:return {**result,'path_fraction':float(alpha),'samples':steps}
        return {**worst,'self_clearance_m':minimum_self,'samples':steps}
