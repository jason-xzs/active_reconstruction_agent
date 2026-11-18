"""Reject joint branches that swing a held object far beyond its commanded move.

Uses robot forward kinematics only. These are executor limits, not observed
object-pose estimates, a grasp planner, or an asset acceptance criterion.
"""
import numpy as np
from scipy.spatial.transform import Rotation, Slerp


LIMITS={'maximum_chord_deviation_m':.025,'maximum_orientation_deviation_deg':20.}


def held_path_diagnostic(ik,current,goal):
    current=np.asarray(current);goal=np.asarray(goal)
    p0,r0=ik.hand_pose(current);p1,r1=ik.hand_pose(goal)
    expected=Slerp([0,1],Rotation.from_matrix([r0,r1]))
    position_error=angle_error=0.
    samples=max(40,int(np.ceil(np.max(abs(goal-current))/.02))+1)
    for alpha in np.linspace(0,1,samples):
        p,r=ik.hand_pose(current*(1-alpha)+goal*alpha)
        position_error=max(position_error,float(np.linalg.norm(p-(p0*(1-alpha)+p1*alpha))))
        angle_error=max(angle_error,float(np.degrees(Rotation.from_matrix(r@expected(alpha).as_matrix().T).magnitude())))
    return dict(maximum_chord_deviation_m=position_error,maximum_orientation_deviation_deg=angle_error,
                allowed=position_error<=LIMITS['maximum_chord_deviation_m'] and angle_error<=LIMITS['maximum_orientation_deviation_deg'])
