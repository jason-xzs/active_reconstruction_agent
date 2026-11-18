"""Audit rejected frames with prior measured points and known robot CAD only.

The hand-propagated point hypothesis is diagnostic, never a registered pose.
No target mesh, simulator object pose or failed depth is fused.
"""
from _bootstrap import ROOT
import argparse,json
from pathlib import Path
import numpy as np
from PIL import Image
from geometry.robot_visibility import GripperVisibility
from sensing.measured_depth import surface_packet
from sensing.vision_geometry import transform


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--run',type=Path,required=True)
    parser.add_argument('--output',type=Path,required=True)
    args=parser.parse_args()
    if args.output.exists():raise ValueError('Preserve earlier visibility diagnoses')
    rows=[json.loads(line) for line in (args.run/'tracking_observations.jsonl').read_text().splitlines()]
    previous=None;used=set();checks=[]
    for row in rows:
        if row.get('registration_valid'):
            previous=row;continue
        phase=row['robot_action_phase']
        if previous is None or phase in used:continue
        used.add(phase)
        rgb=np.array(Image.open(previous['rgb']).convert('RGB'))
        depth=np.load(previous['depth_npy']);mask=np.load(previous['mask_npy'])
        points,_,_=surface_packet([previous],[rgb],[mask],[depth])
        points=points[np.linspace(0,len(points)-1,min(1500,len(points))).astype(int)]
        oldhand=np.array(previous['robot_grippers'][0]['hand_pose_world'])
        newhand=np.array(row['robot_grippers'][0]['hand_pose_world'])
        if row['gripper_closed'] and previous['gripper_closed']:
            predicted=((points-oldhand[:3,3])@oldhand[:3,:3])@newhand[:3,:3].T+newhand[:3,3]
        else:predicted=points
        camera=transform(row['camera_pos_xyz'],row['camera_quat_wxyz'])
        pc=(predicted-camera[:3,3])@camera[:3,:3]
        fx,fy,cx,cy=row['intrinsics'];h,w=rgb.shape[:2]
        uv=pc[:,:2]/np.maximum(pc[:,2,None],1e-9)*[fx,fy]+[cx,cy]
        inside=(pc[:,2]>.1)&(uv[:,0]>=0)&(uv[:,0]<w)&(uv[:,1]>=0)&(uv[:,1]<h)
        counts={}
        for arm in ('left','right','both'):
            for geometry in ('hand_only','hand_and_arm'):
                states=[]
                for original in row['robot_grippers']:
                    if arm!='both' and original['arm']!=arm:continue
                    state=dict(original)
                    if geometry=='hand_only':
                        state.pop('arm_link_poses_world',None);state.pop('arm_joints_rad',None)
                    states.append(state)
                record=dict(row,robot_grippers=states)
                clear=GripperVisibility(record).unoccluded(camera[:3,3],predicted)
                counts[f'{arm}_{geometry}_unoccluded']=int((inside&clear).sum())
        checks.append(dict(step=row['step'],phase=phase,prior_registered_step=previous['step'],
            sampled_prior_points=len(points),predicted_inside_frustum=int(inside.sum()),
            actual_foreground_pixels=int(np.load(row['mask_npy']).sum()),**counts))
    report=dict(source_run=str(args.run.resolve()),GT_read=False,API_calls=0,
        failed_frame_fused=False,checks=checks,
        limitations=['Prior visible points propagated with measured holder FK; slip and target self-occlusion are not certified.',
            'Counts concern sampled prior landmarks, not dense depth pixels or complete object visibility.',
            'Only first rejected frame in each phase; causal robot planning still requires prospective validation.'])
    args.output.write_text(json.dumps(report,indent=2))
    print(json.dumps(report,indent=2))


if __name__=='__main__':main()
