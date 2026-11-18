"""One real model decision on frozen robot feedback; execute NO physical motion."""
from _bootstrap import ROOT
import argparse,json,os
from pathlib import Path
import numpy as np
from harness.codex_agent import CodexHarnessAgent
from motion.path_rejection_feedback import explain
from motion.dual_arm_safety import DualArmSafety
from motion.wrist_camera import matrix_from_wxyz


def main():
    p=argparse.ArgumentParser();p.add_argument('--input',type=Path,required=True);p.add_argument('--diagnosis',type=Path,required=True)
    p.add_argument('--output',type=Path,required=True);a=p.parse_args();out=a.output.resolve();out.mkdir(parents=True,exist_ok=False)
    packet=json.loads(a.input.read_text());diagnosis=json.loads(a.diagnosis.read_text());state=packet['snapshot']['measured_state'];obs=packet['observation']
    assert obs['last_action_feedback']['action']==diagnosis['source_action']
    feedback=dict(obs['last_action_feedback'],robot_path_rejections=[explain(r,r['alpha'],diagnosis['source_action']['arm']) for r in diagnosis['failures'][:3]])
    obs=dict(obs,last_action_feedback=feedback,depth_inspection_available=False);state=dict(state,last_action_feedback=feedback)
    os.environ['HARNESS_EXPERIENCE_LIBRARY']=''
    configuration=json.loads((a.input.parent.parent/'memory/robot_configuration.json').read_text())
    agent=CodexHarnessAgent(out,configuration);agent.state_provider=lambda:state
    try:
        action=agent.act(obs,[Path(p) for p in packet['images']])
        result=dict(action=action,physical_motion_executed=False,new_feedback_delivered=True,GT_used=False,
            scope='Frozen single-decision recovery probe, not a new successful grasp or full robot episode')
        if action['tool']=='move_arm':
            s=DualArmSafety((np.array([-.58,0,.75]),[1,0,0,0]),(np.array([.58,0,.75]),[0,0,0,1]))
            q=[np.array(state[n+'_joints_rad']) for n in ('left','right')];index=('left','right').index(action['arm']);rejected=[]
            def check(candidate):
                for alpha in np.linspace(0,1,max(40,int(np.ceil(np.max(abs(candidate-q[index]))/.02))+1)):
                    trial=[r.copy() for r in q];trial[index]=q[index]*(1-alpha)+candidate*alpha;d=s.check(*trial)
                    detail=explain(d,alpha,action['arm'])
                    if detail['violations']:rejected.append(detail);return False
                return True
            try:
                s.ik.solve_hand(q[index],np.array(action['position_xyz']),matrix_from_wxyz(action['quaternion_wxyz']),*s.roots[index],accept_solution=check)
                result['same_robot_path_check_passed']=True
            except ValueError as exc:result.update(same_robot_path_check_passed=False,rejection=str(exc),path_rejections=rejected[:3])
        (out/'result.json').write_text(json.dumps(result,indent=2));print(json.dumps(result))
    finally:agent.close()


if __name__=='__main__':main()
