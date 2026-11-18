"""Recheck saved failed camera routes with identical measured robot states."""
from _bootstrap import ROOT
import argparse,hashlib,json
from pathlib import Path
import numpy as np
from scipy.spatial.transform import Rotation
from motion.franka_camera_ik import FrankaCameraIK
from motion.dual_arm_safety import DualArmSafety
from motion.observer_detour import plan_observer_detour,ObserverRouteUnavailable
from motion.wrist_camera import matrix_from_wxyz


def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--runs',type=Path,nargs='+',required=True)
    p.add_argument('--output',type=Path,required=True);p.add_argument('--check-holder-first',action='store_true');a=p.parse_args()
    rows=[];files={}
    for run in a.runs:
        first=json.loads((run/'observations.jsonl').read_text().splitlines()[0])
        roots=[]
        for robot in first['robot_grippers']:
            matrix=np.asarray(robot['arm_link_poses_world']['panda_link0'])
            quat=Rotation.from_matrix(matrix[:3,:3]).as_quat()[[3,0,1,2]]
            roots.append((matrix[:3,3],quat))
        ik=FrankaCameraIK();safety=DualArmSafety(*roots,camera_arms=(False,True))
        file=run/'events.json';files[str(file)]=hashlib.sha256(file.read_bytes()).hexdigest()
        events=json.loads(file.read_text())
        if a.check_holder_first:
            step=next(e['step'] for e in events if e.get('action')=='view_endpoint_screening')
            tracking=run/'tracking_observations.jsonl'
            candidates=[json.loads(line) for line in tracking.read_text().splitlines()]
            record=min(candidates,key=lambda row:abs(row['step']-step))
            if record['step']!=step:raise ValueError('Missing exact measured holding anchor')
            anchor=np.asarray(record['robot_grippers'][0]['hand_pose_world'])[:3,:3]
        for index,e in enumerate(events):
            if e.get('action')!='observer_route_rejected':continue
            left,right=map(np.asarray,e['joints'])
            predicted=ik.optical_kinematics(right)[2]@matrix_from_wxyz(roots[1][1]).T+roots[1][0]
            error=float(np.linalg.norm(predicted-np.asarray(e['eye'])))
            if error>.003:raise ValueError('Recorded root/optical-eye mismatch '+str(error))
            row=dict(source=str(file),event=index,step=e['step'],eye_FK_error_m=error,old_rejections=e['rejected'])
            try:
                route=plan_observer_detour(ik,safety,roots,left,right,e['eye'],e['goal'],e['focus'],expanded=True)
                row.update(new_route=route,feasible=True)
            except ObserverRouteUnavailable as ex:
                row.update(feasible=False,new_rejections=ex.rejected)
                if a.check_holder_first:
                    from motion.inspection_sequence import plan_inspection_sequence
                    from motion.inspection_candidates import inspection_focus,observer_offset
                    choice=next(x.get('agent_action') or x.get('local_view_action') for x in reversed(events[:index])
                        if x.get('agent_action') or x.get('local_view_action'))
                    rotation=Rotation.from_euler('z',choice['yaw_deg'],degrees=True).as_matrix()@Rotation.from_euler('y',choice['tilt_deg'],degrees=True).as_matrix()@Rotation.from_euler('x',choice.get('roll_deg',0),degrees=True).as_matrix()@anchor
                    meta=json.loads((run/'metadata.json').read_text())
                    focus=inspection_focus(e['focus'],meta.get('adaptive_lift_height',False))
                    hand=ik.link_transforms(left,*roots[0])['panda_hand']
                    try:
                        alternate=plan_inspection_sequence(ik,safety,roots,left,right,hand,e['eye'],e['focus'],focus,rotation,observer_offset(choice))
                        row.update(feasible=True,new_route=alternate)
                    except ValueError as error:
                        row['holder_first_rejection']=str(error)
                        try:
                            alternate=plan_inspection_sequence(ik,safety,roots,left,right,hand,e['eye'],e['focus'],focus,rotation,observer_offset(choice),coordinated=True)
                            row.update(feasible=True,new_route=alternate)
                        except ValueError as second:row['coordinated_rejection']=str(second)
            rows.append(row);print(run.name,index,row['feasible'],row.get('new_route',{}).get('route'),flush=True)
        report=dict(attempted=len(rows),new_feasible=sum(r['feasible'] for r in rows),rows=rows,GT_read=False,API_calls=0,
            sources=files,check_holder_first=a.check_holder_first,
            code_sha256={name:hashlib.sha256((ROOT/'src/motion'/name).read_bytes()).hexdigest() for name in ('observer_detour.py','inspection_sequence.py')},
            scope='All saved rejected observer paths in preselected runs, identical endpoints/joints and recorded robot roots. Original clearance gates retained. Kinematic planning only; no physical execution or sensor tracking success implied.')
        a.output.write_text(json.dumps(report,indent=2))


if __name__=='__main__':main()
