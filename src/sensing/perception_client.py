"""Simulator-independent perception IPC; no object handle or label input."""
import json,os,subprocess,select,time
from pathlib import Path
import imageio.v2 as imageio
import numpy as np
from runtime.response_protocol import persistent_service_wait

ROOT=Path(__file__).resolve().parents[2]


def refresh_rendered_cameras(sim,cameras):
    """Capture current physics state without advancing it or sensor time.

    Phase-transition observations can occur between scheduled render ticks.
    Reading current FK beside the last RGB would falsely stamp them synchronized.
    IsaacLab update(force_recompute=True) reads the freshly rendered buffers.
    """
    sim.render()
    for camera in cameras:camera.update(0.,force_recompute=True)


class PerceptionClient:
    def __init__(self,output,mode,target,*,camera_names=None):
        self.output=Path(output);self.mode=mode;self.directory=self.output/'vision';self.directory.mkdir(parents=True,exist_ok=True)
        self.camera_names=frozenset(camera_names) if camera_names is not None else None
        self.sequence=0
        (self.directory/'rgb').mkdir(exist_ok=True);(self.directory/'depth').mkdir(exist_ok=True)
        self.log=(self.directory/'worker.log').open('w')
        python=os.getenv('VIGA_PYTHON','/share/personal/xiangzishang/omnisugar/envs/viga/bin/python')
        self.process=subprocess.Popen([python,str(ROOT/'scripts/perception_worker.py'),str(output),mode,target],stdin=subprocess.PIPE,stdout=subprocess.PIPE,stderr=self.log,text=True,bufsize=1)
        self.read('READY',120)

    def read(self,prefix,timeout=720):
        deadline=time.monotonic()+timeout if timeout is not None else float('inf')
        while time.monotonic()<deadline:
            ready,_,_=select.select([self.process.stdout],[],[],1.)
            if ready:
                line=self.process.stdout.readline().strip()
                if line.startswith(prefix):return line[len(prefix):].strip()
                if line.startswith('ERROR'):
                    if line.split(maxsplit=1)[-1]=='BudgetExceeded':
                        from runtime.request_budget import BudgetExceeded
                        raise BudgetExceeded('Perception stopped at the shared pre-send budget limit; no provider failure implied')
                    raise RuntimeError('Perception '+line)
            if self.process.poll() is not None:raise RuntimeError('Perception process exited')
        raise TimeoutError('Perception operation timed out')

    def call(self,packet):
        self.sequence+=1
        sequence=self.sequence
        packet=dict(packet)
        packet['observation_sequence']=sequence
        if 'records' in packet:
            packet['records']=[dict(r,observation_sequence=sequence) for r in packet['records']]
        requests=self.directory/'requests';requests.mkdir(exist_ok=True)
        responses=self.directory/'responses';responses.mkdir(exist_ok=True)
        request_path=requests/f'{sequence:06d}_{packet["op"]}.json'
        request_path.write_text(json.dumps(packet,indent=2))
        if packet['op']=='observe':
            step=packet['records'][0]['step']
            # Compatibility entry: latest request for this physical step.
            # The ordered archive above preserves every call, including locks.
            (self.directory/f'request_{step:06d}.json').write_text(json.dumps(packet,indent=2))
        self.process.stdin.write(json.dumps(packet)+'\n');self.process.stdin.flush()
        started=time.monotonic()
        event={'sequence':sequence,'op':packet['op'],'step':packet.get('records',[{}])[0].get('step'),
               'request':str(request_path.relative_to(self.directory))}
        try:
            result=json.loads(self.read('RESULT',None if persistent_service_wait() else 720))
            result['observation_sequence']=sequence
            if packet['op']=='observe':
                steps={r['step'] for r in packet['records']}
                if len(steps)!=1:raise ValueError('Observation cameras are not synchronized')
                step=next(iter(steps))
                if result.get('step',step)!=step:raise ValueError('Perception returned a stale step')
                if any(r.get('step')!=step for r in result.get('records',[])):
                    raise ValueError('Perception returned stale camera records')
                result['step']=step
            response_path=responses/f'{sequence:06d}_{packet["op"]}.json'
            response_path.write_text(json.dumps(result,indent=2))
            event.update(status='completed',response=str(response_path.relative_to(self.directory)))
            return result
        except Exception as error:
            event.update(status='failed',error_type=type(error).__name__,error_reason=str(error)[:400])
            if 'result' in locals():
                rejected=responses/f'{sequence:06d}_{packet["op"]}_rejected.json'
                rejected.write_text(json.dumps(result,indent=2))
                event['rejected_response']=str(rejected.relative_to(self.directory))
            raise
        finally:
            event['elapsed_s']=time.monotonic()-started
            with (self.directory/'request_index.jsonl').open('a') as stream:stream.write(json.dumps(event)+'\n')

    def observe(self,frames,hand_pose,step,phase,opening,ground=False,initialize=False,*,allow_grounding=True):
        allowed=getattr(self,'camera_names',None)
        if allowed is not None and any(frame['camera'] not in allowed for frame in frames):
            raise ValueError('Camera outside perception context; rejected before IPC')
        records=[]
        sequence=self.sequence+1
        for frame in frames:
            name=frame['camera'];rgb=self.directory/'rgb'/f'{step:06d}_{name}_{sequence:06d}.png';imageio.imwrite(rgb,frame['rgb'])
            depth=None
            if frame.get('depth') is not None:
                from sensing.measured_depth import depth_allowed
                if not depth_allowed(self.mode,name):raise ValueError('Depth violates sensor mode')
                depth=self.directory/'depth'/f'{step:06d}_{name}_{sequence:06d}.npy';np.save(depth,frame['depth'])
            records.append({k:v for k,v in frame.items() if k not in ('rgb','depth')})
            records[-1].update(rgb=str(rgb),depth_npy=str(depth) if depth else None,step=int(step),timestamp_s=float(frame.get('timestamp_s',step/120)))
        result=self.call({'op':'observe','records':records,'hand_pose':np.asarray(hand_pose).tolist(),'phase':phase,
            'ground':ground,'initialize':initialize,'gripper_opening_m':opening,'allow_grounding':allow_grounding})
        with (self.output/'perception.jsonl').open('a') as f:
            f.write(json.dumps({'step':step,**{k:v for k,v in result.items() if k!='records'}})+'\n')
        # Preserve the measured RGB packet, including estimated object pose,
        # for correspondence tools and replay. Online reconstruction still gets
        # only its explicitly published causal observation cutoff.
        if result.get('records'):
            with (self.output/'vision/observed_records.jsonl').open('a') as f:
                f.write(''.join(json.dumps(r)+'\n' for r in result['records']))
        return result

    def close(self):
        if self.process.poll() is None:
            self.process.stdin.write('{"op":"close"}\n');self.process.stdin.flush()
            try:self.process.wait(timeout=10)
            except subprocess.TimeoutExpired:self.process.terminate();self.process.wait(timeout=5)
        self.log.close()
