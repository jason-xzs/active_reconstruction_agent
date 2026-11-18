"""Summarize actual grasp actions; no target state or motion is inferred."""
import numpy as np


def grasp_retry_history(actions):
    closures=[];judgments=[]
    for row in actions:
        if row.get('purpose')!='manipulation':continue
        action=row['action'];before=row.get('before',{});after=row.get('after',{})
        if action['tool']=='finish_grasp':
            judgments.append(dict(held=action['held'],reason=action.get('reason','')))
        if action['tool']!='set_gripper' or action.get('arm')!='left':continue
        opening=before.get('left_gripper_opening_m')
        if opening is None or opening<.03 or action['opening_m']>opening-.01:continue
        closures.append(dict(physics_step=before.get('physics_step'),hand_pose_world=before.get('left_hand_pose_world'),
            measured_opening_before_m=opening,commanded_opening_m=action['opening_m'],
            measured_opening_after_m=after.get('left_gripper_opening_m'),agent_reason=action.get('reason','')))
    rotations=[np.asarray(r['hand_pose_world'])[:3,:3] for r in closures if r['hand_pose_world'] is not None]
    change=max((float(np.degrees(np.arccos(np.clip((np.trace(r@rotations[0].T)-1)/2,-1,1)))) for r in rotations),default=None)
    return dict(closure_commands=len(closures),recent_closures=closures[-4:],recent_visual_judgments=judgments[-3:],
        maximum_closure_orientation_change_deg=change,
        scope='Robot-only action history and agent judgments, not object localization or an independent grasp certificate. No recovery motion is selected.')
