"""Two real CLI handoffs through the harness; no robot or geometry mutations."""
from _bootstrap import ROOT
import argparse,json,os,secrets
from pathlib import Path
from harness.codex_agent import CodexHarnessAgent


class Probe(CodexHarnessAgent):
    def _tool(self,name,args):
        if name=='save_lesson':
            self.received.append(dict(args))
            self.submitted=dict(tool='transport_probe',reason='No motion executed');self.proxy.handoff=True
            return dict(status='probe_received',end_turn_now=True)
        if name=='observe':return self.snapshot
        raise ValueError('Transport probe permits only observe/save_lesson; no action or memory reads')


def main():
    p=argparse.ArgumentParser();p.add_argument('--output',type=Path,required=True);a=p.parse_args();a.output.mkdir(parents=True,exist_ok=False)
    os.environ['HARNESS_SESSION_STRATEGY']='resume-purpose';os.environ['HARNESS_EXPERIENCE_LIBRARY']=''
    agent=Probe(a.output,dict(robot='transport_probe_no_motion',no_camera_calibration=True));agent.received=[]
    marker='probe_'+secrets.token_hex(8)
    try:
        for index in range(2):
            task=('This is a transport-only integration probe. Robot motion is prohibited. '
                'Call save_lesson once with name=probe, evidence_sequence=1, and diagnosis containing '+marker+'.' if index==0 else
                'This is step two of the transport-only probe. Do not move or call memory. Call save_lesson once with name=probe, evidence_sequence=1, and diagnosis containing the exact unique probe marker from the previous conversational turn. It is deliberately absent from the current state and prompt.')
            agent.act(dict(phase='rgb_control',camera_purpose='manipulation',task_stage='transport_probe',task=task),[])
        routes=[json.loads((agent.directory/f'turn_{i:02d}/session_route.json').read_text()) for i in (1,2)]
        assert marker not in (agent.directory/'turn_02/prompt.txt').read_text()
        assert marker in agent.received[-1]['diagnosis']
        assert routes[1]['resumed_thread']==agent.threads['manipulation']
        result=dict(status='passed',same_thread_after_tool_handoff=True,marker_recalled_without_host_reinjection=True,
            robot_motion_executed=False,scope='Actual CLI/harness continuation correctness, not reconstruction quality or lower cost')
        (a.output/'result.json').write_text(json.dumps(result,indent=2));print(json.dumps(result))
    finally:agent.close()


if __name__=='__main__':main()
