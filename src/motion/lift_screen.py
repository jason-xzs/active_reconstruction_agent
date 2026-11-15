"""Choose a bounded lift from measured robot state before making the motion."""
import numpy as np
from scipy.spatial.transform import Rotation,Slerp


def select_lift(ik,safety,roots,joints,hand,focus,eye,rotation_goal,moving_observer=True,
                max_height_m=None):
    start=[np.asarray(q).copy() for q in joints];hand=np.asarray(hand);focus=np.asarray(focus);eye=np.asarray(eye)
    offset=hand[:3,:3].T@(focus-hand[:3,3]);eye_offset=eye-focus
    rotation_goal=np.asarray(rotation_goal);rotations=Slerp([0,1],Rotation.from_matrix(np.stack([hand[:3,:3],rotation_goal])))
    angle=(Rotation.from_matrix(rotation_goal)*Rotation.from_matrix(hand[:3,:3]).inv()).magnitude()
    rejected=[]
    heights=(.16,.14,.12,.10,.08)
    if max_height_m is not None:
        if not np.isfinite(max_height_m) or max_height_m < .08:
            raise ValueError('Lift visibility bound must be at least 8 cm')
        heights=tuple(h for h in heights if h <= float(max_height_m)+1e-9)
        if not heights:
            heights=(.08,)
    for height in heights:
        previous=[q.copy() for q in start];samples=0;minimum=float('inf')
        count=max(int(np.ceil(height/.01)),int(np.ceil(angle/np.radians(5))))
        try:
            for fraction in np.linspace(0,1,count+1)[1:]:
                point=focus+np.array([0.,0.,height*fraction]);rotation=rotations(fraction).as_matrix()
                left=ik.solve_hand(previous[0],point-rotation@offset,rotation,*roots[0])
                right=ik.solve(previous[1],point+eye_offset,point,*roots[1])['joints'] if moving_observer else previous[1].copy()
                steps=max(2,int(max(np.max(abs(left-previous[0])),np.max(abs(right-previous[1])))/.025)+1)
                for alpha in np.linspace(0,1,steps):
                    check=safety.check(previous[0]+alpha*(left-previous[0]),previous[1]+alpha*(right-previous[1]));samples+=1
                    minimum=min(minimum,check['self_clearance_m'])
                    if check['inter_arm_clearance_m']<.025 or check['self_clearance_m']<0:
                        raise ValueError('predicted_lift_clearance')
                previous=[left,right]
        except ValueError as error:
            rejected.append(dict(height_m=height,reason=str(error)));continue
        return dict(height_m=height,rejected=rejected,path_samples=samples,minimum_self_clearance_m=minimum,
            GT_read=False,scope='Sampled kinematic preflight; original runtime collision, visibility, registration and lift verification remain required.')
    raise ValueError('No feasible lift in the measured 8-16 cm range')
