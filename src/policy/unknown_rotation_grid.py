"""Shared robot-orientation candidates for a declared acquisition ablation.

No camera extrinsics, object pose, image pool, or reference geometry. Uniform
means a fixed ordered rotation grid; diversity means max-min SO(3), not geometric
surface NBV. Both use exactly the same candidates as the constrained agent.
"""
import numpy as np
from scipy.spatial.transform import Rotation


def framing_issues(records):
    """Conservative mask-margin check, not proof of full-object visibility."""
    issues=[]
    for row in records:
        camera=row.get('source_camera')
        if not row.get('mask_npy'):
            issues.append(dict(camera=camera,reason='missing_observed_mask'));continue
        mask=np.load(row['mask_npy']).astype(bool)
        y,x=np.where(mask)
        if not len(x):
            issues.append(dict(camera=camera,reason='empty_observed_mask'));continue
        height,width=mask.shape
        margin=int(min(x.min(),y.min(),width-1-x.max(),height-1-y.max()))
        required=max(8,int(np.ceil(.1*max(np.ptp(x)+1,np.ptp(y)+1))))
        if margin<required:
            issues.append(dict(camera=camera,reason='target_mask_near_image_edge',margin_pixels=margin,required_margin_pixels=required))
    return issues


class RotationGrid:
    def __init__(self,policy):
        if policy not in ('agent','uniform','rotation_diversity'):raise ValueError('Unknown rotation-grid selector')
        self.policy=policy;self.anchor=None;self.attempted=[];self.reached=[];self.capture_steps=[];self.framing_issues=[]

    def capture(self,records,state,stage):
        if stage!='held_inspection':return
        self.capture_steps.append(state['physics_step'])
        if self.anchor is not None:return
        if {r.get('source_camera') for r in records}!={'top','wrist_right'}:return
        self.framing_issues=framing_issues(records)
        if self.framing_issues:return
        self.anchor=np.array(state['left_hand_pose_world']);self.right_anchor=np.array(state['right_hand_pose_world'])
        self.anchor_step=state['physics_step']
        self.reached=[self.anchor[:3,:3]]

    def candidates(self):
        if self.anchor is None:return []
        eulers=[(15,0,0),(0,15,0),(-15,0,0),(0,-15,0),(0,0,15),(0,0,-15),
                (15,15,0),(-15,15,0),(15,-15,0),(-15,-15,0),(30,0,0),(0,30,0),(-30,0,0),(0,-30,0)]
        rows=[]
        for i,xyz in enumerate(eulers):
            if i in self.attempted:continue
            rotation=Rotation.from_euler('xyz',xyz,degrees=True).as_matrix()@self.anchor[:3,:3]
            q=Rotation.from_matrix(rotation).as_quat()
            separation=min(float(np.degrees(Rotation.from_matrix(r.T@rotation).magnitude())) for r in self.reached)
            rows.append(dict(id=i,arm='left',position_xyz=self.anchor[:3,3].tolist(),quaternion_wxyz=[float(q[3]),*q[:3].tolist()],
                relative_world_xyz_deg=list(xyz),nearest_reached_orientation_deg=separation))
        return rows

    def packet(self):
        rows=self.candidates();required=None
        if rows and self.policy!='agent':
            required=(rows[0] if self.policy=='uniform' else max(rows,key=lambda r:(r['nearest_reached_orientation_deg'],-r['id'])))['id']
        return dict(name='shared_rotation_grid_v2',selector=self.policy,active=self.anchor is not None,
            activation_step=getattr(self,'anchor_step',None),candidates=rows,required_candidate_id=required,
            framing_issues=self.framing_issues,
            attempted_candidate_ids=self.attempted,
            scope='Fixed observer after a simultaneous held top/right capture. All methods share robot orientation candidates. Diversity is SO(3) proprioception, NOT geometric NBV.',
            instruction='Before activation, frame the held target with image margins and save top AND right together. If framing_issues is nonempty the grid remains inactive: inspect photos and move the observing camera or object before another paired capture. Masks can miss clipped surfaces, so also visually verify the whole target. After activation choose a listed left pose (required candidate for baseline), keep observer fixed and gripper closed; inspect actual feedback and capture both cameras at useful new poses. No automatic motion or capture is executed.')

    def record_attempt(self,action,feedback):
        if self.anchor is None or action.get('tool')!='move_arm':return
        row=next((r for r in self.candidates() if np.linalg.norm(np.array(r['quaternion_wxyz'])-np.array(action['quaternion_wxyz']))<1e-4 or np.linalg.norm(np.array(r['quaternion_wxyz'])+np.array(action['quaternion_wxyz']))<1e-4),None)
        if row is None:return
        self.attempted.append(row['id'])
        if feedback.get('reached'):
            q=action['quaternion_wxyz'];self.reached.append(Rotation.from_quat([*q[1:],q[0]]).as_matrix())


def validate_grid_action(action,packet):
    if not packet or not packet.get('active'):return
    if action['tool']=='set_gripper':raise ValueError('Rotation-grid acquisition keeps the established grip closed; report incomplete if holding is lost')
    if action['tool']!='move_arm':return
    rows=packet['candidates'];required=packet.get('required_candidate_id')
    if required is not None:rows=[r for r in rows if r['id']==required]
    p=np.array(action['position_xyz']);q=np.array(action['quaternion_wxyz'])
    for row in rows:
        v=np.array(row['quaternion_wxyz'])
        if action['arm']==row['arm'] and np.linalg.norm(p-row['position_xyz'])<1e-5 and min(np.linalg.norm(q-v),np.linalg.norm(q+v))<1e-4:return
    raise ValueError('Shared acquisition protocol requires a listed candidate; no motion executed. Current protocol: '+__import__('json').dumps(packet))
