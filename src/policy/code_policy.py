"""Official Code as Policies notebook LMP + LMPFGen, with Astra/Isaac adapters.

The upstream cell is executed byte-for-byte, hash checked against provenance.
The transport, observation packet and bounded robot primitives are local adapters.
"""
from __future__ import annotations
import ast
import base64
import hashlib
import json
import math
import os
from pathlib import Path
import sys
import time
import types
import urllib.request
import urllib.error
import http.client
from policy.agent_gateway import AgentConfig, AgentAPIError, classify_http_error
from runtime.response_protocol import normalize_response, ResponseServiceError, wait_for_service_retry, service_attempts, service_retry_exhausted
from runtime.request_budget import BudgetExceeded, request_json

ROOT = Path(__file__).resolve().parents[2]
UPSTREAM = ROOT / 'vendor/code_as_policies'
SAFE_BUILTINS = {k: v for k, v in vars(__import__('builtins')).items()
                 if k in ('abs','min','max','sum','len','range','enumerate','zip','float','int','bool','list','dict','tuple','round','sorted')}


class PolicyValidationError(AgentAPIError):
    """Provider responded, but generated actions remained invalid after feedback."""


class ExplorationUnavailable(AgentAPIError):
    """Physical search exhausted; an LLM code retry cannot manufacture a path."""
    stop_reason='exploration_search_exhausted'


def phase_prompt(full_prompt, phase):
    """Camera-only decisions need camera rules, not the entire manipulation manual.

    Select from the same prompt source so bounds and phase instructions cannot
    diverge between two maintained copies. Execution guards remain unchanged.
    """
    if phase not in ('bootstrap', 'park_observer', 'inspect_grasp'):
        return full_prompt
    paragraphs=full_prompt.strip().split('\n\n')
    camera=next(line for line in full_prompt.splitlines() if line.startswith('- observe_object('))
    selected=[paragraphs[0], camera]
    if phase in ('bootstrap','park_observer'):
        selected[0]=selected[0].replace('the unobstructed BEFORE-GRASP reference, ', '')
    for paragraph in paragraphs[1:]:
        if paragraph.startswith(('Only call the primitive', 'Use dictionary indexing',
                                 'If motion_feedback reports', 'During phase '+phase)):
            selected.append(paragraph)
    selected.append('Use ONLY observe_object in this phase. Current RGB, measured pose, policy_rejection and physical execution feedback override older reconstruction requests. Return one short Python program; do not claim the commanded view was reached.')
    return '\n\n'.join(selected)


def validate_policy(code):
    tree = ast.parse(code)
    if len(list(ast.walk(tree))) > 1500:
        raise ValueError('Policy too large')
    for node in ast.walk(tree):
        if isinstance(node, (ast.Import, ast.ImportFrom, ast.While, ast.ClassDef, ast.With, ast.Try, ast.Global, ast.Nonlocal)):
            raise ValueError('Unsupported policy statement')
        if isinstance(node, ast.Attribute):
            if not isinstance(node.value, ast.Name) or node.value.id != 'math' or node.attr not in ('sin','cos','atan2','sqrt','pi','radians','degrees'):
                raise ValueError('Only bounded math attributes allowed')
        if isinstance(node, ast.Name) and (node.id.startswith('_') or node.id in ('open','exec','eval','compile','globals','locals','getattr','setattr','input')):
            raise ValueError('Policy name forbidden')
    return tree


def reusable_exploration_program(code):
    """Cache adaptive programs, never fixed actions; execution guards still run."""
    tree=validate_policy(code);tainted=set()
    defined={n.name for n in ast.walk(tree) if isinstance(n,ast.FunctionDef)}
    available=set(SAFE_BUILTINS)|defined|{'get_observation','observe_object','reorient_and_observe'}
    if any(isinstance(n,ast.Call) and isinstance(n.func,ast.Name) and n.func.id not in available for n in ast.walk(tree)):
        return False
    def dependent(node):
        return any(isinstance(n,ast.Name) and n.id in tainted or
            isinstance(n,ast.Call) and isinstance(n.func,ast.Name) and n.func.id=='get_observation'
            for n in ast.walk(node))
    for _ in range(20):
        before=set(tainted)
        for node in ast.walk(tree):
            targets=[];value=None
            if isinstance(node,ast.Assign):targets=node.targets;value=node.value
            elif isinstance(node,ast.For):targets=[node.target];value=node.iter
            if value is not None and dependent(value):
                tainted.update(n.id for target in targets for n in ast.walk(target) if isinstance(n,ast.Name))
        if tainted==before:break
    primitives={}
    for node in ast.walk(tree):
        if isinstance(node,ast.Call) and isinstance(node.func,ast.Name) and node.func.id in ('observe_object','reorient_and_observe'):
            count=3 if node.func.id=='observe_object' else 4
            if len(node.args)<count or not all(dependent(arg) for arg in node.args[:count]):return False
            primitives[node.func.id]=True
    return len(primitives)==2


def upstream_namespace(transport):
    notebook = json.loads((UPSTREAM / 'Interactive_Demo.ipynb').read_text())
    provenance = json.loads((UPSTREAM / 'provenance.json').read_text())
    cell = next(c for c in provenance['cells'] if c['index'] == 5)
    source = ''.join(notebook['cells'][cell['index']]['source'])
    if hashlib.sha256(source.encode()).hexdigest() != cell['sha256']:
        raise RuntimeError('Official Code as Policies source hash mismatch')
    class UnusedLegacyAPIError(Exception): pass
    ns = {'ast': ast, 'astunparse': types.SimpleNamespace(unparse=ast.unparse),
          'openai': types.SimpleNamespace(Completion=transport),
          'RateLimitError': UnusedLegacyAPIError, 'APIConnectionError': UnusedLegacyAPIError,
          'highlight': lambda s,*a:s, 'PythonLexer': lambda:None, 'TerminalFormatter':lambda:None}
    exec(compile(source, str(UPSTREAM / 'Interactive_Demo.ipynb') + ':cell5', 'exec'), ns)
    # The notebook uses exec(code, globals, locals), which hides top-level local
    # assignments from comprehensions/helper functions. Keep upstream LMP/FGen
    # unchanged; adapt this Python execution boundary to one shared namespace.
    def robot_exec(code, gvars=None, lvars=None):
        validate_policy(code)
        scope = {**(gvars or {}), **(lvars or {})}
        scope['__builtins__'] = SAFE_BUILTINS
        exec(compile(code, '<robot-policy>', 'exec'), scope, scope)
        if lvars is not None:
            lvars.update({k:v for k,v in scope.items() if k != '__builtins__'})
    ns['exec_safe'] = robot_exec
    # Upstream FGen discovers calls but does not subtract functions defined in
    # the same program. Do not request a second implementation of those names.
    # Presence markers are only used during discovery, never executed.
    original_discovery=ns['LMPFGen'].create_new_fs_from_code
    def discover_missing(self,code_str,other_vars=None,fix_bugs=False,return_src=False):
        tree=validate_policy(code_str)
        defined={n.name:None for n in tree.body if isinstance(n,ast.FunctionDef)}
        return original_discovery(self,code_str,other_vars={**(other_vars or {}),**defined},fix_bugs=fix_bugs,return_src=return_src)
    ns['LMPFGen'].create_new_fs_from_code=discover_missing
    return ns


class CodePolicyAgent:
    def __init__(self, output: Path, config=None):
        self.config = config or AgentConfig.from_env('action')
        if not (self.config.api_key and (self.config.base_url or config is not None)):
            raise AgentAPIError("Missing Astra endpoint/key for Code as Policies")
        self.output = output; (output / 'policies').mkdir(exist_ok=True)
        self.calls = self.successes = self.failures = self.fallbacks = 0
        self.last_error = None; self.observation = {}; self.images = []; self.pending = []
        self.last_code=None;self.reusable_code=None;self.program_reuses=0;self.decisions=0
        self.phase_programs={}
        phase_manifest=os.getenv('AGENT_PHASE_PROGRAMS')
        if phase_manifest:
            manifest=json.loads(Path(phase_manifest).read_text())
            for phase,item in manifest['programs'].items():
                if phase not in ('bootstrap','park_observer','grasp','inspect_grasp'):raise ValueError('Invalid cached policy phase')
                code=Path(item['path']).read_text();validate_policy(code)
                if hashlib.sha256(code.encode()).hexdigest()!=item['sha256']:raise ValueError('Cached policy changed')
                if 'get_observation()' not in code:raise ValueError('Cached policy must read current observation')
                self.phase_programs[phase]=code
            (output/'policies/phase_programs.json').write_text(json.dumps(manifest,indent=2))
        initial_program=os.getenv('AGENT_EXPLORATION_PROGRAM')
        if initial_program:
            code=Path(initial_program).read_text()
            if not reusable_exploration_program(code):raise ValueError('Initial exploration program must use current observations and both action branches')
            self.reusable_code=code
            (output/'policies/initial_exploration.py').write_text(code)
        self.ns = upstream_namespace(self)
        self.variable_vars = {'get_observation': lambda: self.observation,
                              'grasp_object': self.grasp_object,
                              'move_wrist_camera': self.move_wrist_camera, 'observe_object': self.observe_object,
                              'reorient_and_observe': self.reorient_and_observe}
        fixed = {**SAFE_BUILTINS, '__builtins__':SAFE_BUILTINS, 'math':math}
        base = {'stop':[], 'temperature':0, 'engine':self.config.model,'max_tokens':2400,
                'query_prefix':'# request: ', 'query_suffix':'', 'maintain_session':False,
                'include_context':True,'debug_mode':False,'has_return':False}
        fgen = self.ns['LMPFGen']({**base,'prompt_text':(ROOT/'prompts/robot_helpers.txt').read_text()}, fixed, self.variable_vars)
        self.full_prompt=(ROOT/'prompts/robot_policy.txt').read_text()
        self.lmp = self.ns['LMP']('dual_franka', {**base,'prompt_text':self.full_prompt}, fgen, fixed, self.variable_vars)

    def create(self, **legacy):
        """Adapt the upstream Completion interface to actual multimodal Responses."""
        self.calls += 1
        from runtime.request_budget import ledger
        with ledger(self.output) as budget:
            unlimited=budget.get('model_policies',{}).get(self.config.model,{}).get('episode_limits')=='disabled_by_user'
        if self.calls > 40 and not unlimited: raise AgentAPIError('Policy request budget exceeded')
        stem = self.output / 'policies' / f'decision_{self.calls:02d}'
        packet = {'prompt':legacy['prompt'], 'observation':self.observation,
                  'images':[str(p.relative_to(self.output)) for p in self.images]}
        stem.with_suffix('.json').write_text(json.dumps(packet,ensure_ascii=False,indent=2))
        content=[{'type':'input_text','text':legacy['prompt']}]
        for p in self.images:
            content.append({'type':'input_image','image_url':'data:image/png;base64,'+base64.b64encode(p.read_bytes()).decode()})
        body={'model':self.config.model,'reasoning':{'effort':self.config.reasoning_effort},'store':False,
              'max_output_tokens':legacy.get('max_tokens',2400),
              'input':[{'role':'user','content':content}]}
        request=urllib.request.Request(self.config.base_url.rstrip('/')+'/responses',data=json.dumps(body).encode(),
            headers={'Content-Type':'application/json','Authorization':'Bearer '+self.config.api_key,'User-Agent':'active-reconstruction-agent/0.1'},method='POST')
        event={'call':self.calls,'framework':'Code as Policies official LMP/LMPFGen','model':self.config.model,
               'reasoning_effort':self.config.reasoning_effort,'image_count':len(self.images)}
        started=time.monotonic()
        try:
            event['transport_attempts']=[]
            for attempt in service_attempts():
                try:
                    payload=normalize_response(request_json(self.output,'policy',request.full_url,body,dict(request.header_items()),self.config.timeout_s))
                    event['transport_attempts'].append({'status':'received'})
                    break
                except (urllib.error.URLError,TimeoutError,ConnectionError,http.client.RemoteDisconnected,ResponseServiceError) as exc:
                    status=exc.code if isinstance(exc,urllib.error.HTTPError) else None
                    transient=not isinstance(exc,urllib.error.HTTPError) or status in (429,500,502,503,504)
                    if isinstance(exc,ResponseServiceError):transient=exc.retryable
                    event['transport_attempts'].append({'status':'failed','error_type':type(exc).__name__,'http_status':status})
                    if isinstance(exc,ResponseServiceError):event['transport_attempts'][-1].update(exc.diagnostic())
                    if not transient or service_retry_exhausted(attempt):raise
                    print(f'[code-policy] transient connection failure; retry {attempt+1} with physics paused',flush=True)
                    wait_for_service_retry(exc,attempt)
            text=''.join(p.get('text','') for o in payload.get('output',[]) if o.get('type')=='message' for p in o.get('content',[]) if p.get('type')=='output_text').strip()
            if text.startswith('```'):text=text.split('\n',1)[1].rsplit('```',1)[0].strip()
            if not text:raise ValueError('Policy response contains no Python')
            stem.with_suffix('.py').write_text(text+'\n')
            validate_policy(text)
            if self.last_code is None:self.last_code=text
            self.successes+=1
            event.update(status='valid_python',response_model=payload.get('model'),response_id=payload.get('id'),usage=payload.get('usage'))
            return {'choices':[{'text':text}]}
        except BudgetExceeded:
            event.update(status='budget_stopped',error_type='BudgetExceeded')
            raise
        except (urllib.error.URLError, TimeoutError, ConnectionError, http.client.RemoteDisconnected,ResponseServiceError) as exc:
            self.failures+=1;self.last_error=type(exc).__name__
            event.update(status='api_failed',error_type=self.last_error)
            if isinstance(exc,urllib.error.HTTPError):event.update(classify_http_error(exc))
            raise AgentAPIError('Code policy API request failed: '+self.last_error) from None
        except (ValueError, SyntaxError) as exc:
            self.failures+=1;event.update(status='invalid_python',error_type=type(exc).__name__)
            raise ValueError('Generated policy failed Python/AST validation') from None
        finally:
            event['elapsed_s']=time.monotonic()-started
            with (self.output/'agent_api.jsonl').open('a') as stream:stream.write(json.dumps(event)+'\n')
            print(f'[code-policy] call={self.calls} status={event.get("status")}',flush=True)

    def grasp_object(self, offset_xy, surface_offset_z, reason, yaw_deg=0.0):
        from motion.grasp_workspace import visible_center, grasp_workspace, validate_grasp_offsets
        if self.observation['phase']!='grasp': raise ValueError('Grasp requested outside grasp phase')
        xy=[float(v) for v in offset_xy];z=float(surface_offset_z);yaw=float(yaw_deg)
        if not math.isfinite(yaw) or abs(yaw)>90:raise ValueError('Grasp yaw must be in [-90,90] degrees')
        surface=visible_center(self.observation)[2]
        if surface+z<.867:raise ValueError('Finger tips would intersect table; increase hand height to at least 0.867 m')
        validate_grasp_offsets(xy,z,grasp_workspace(self.observation))
        for attempt in self.observation.get('previous_attempts',[]):
            if not attempt.get('success') and abs(attempt['grasp_offset_z']-z)<.001 and sum(abs(a-b) for a,b in zip(xy,attempt['grasp_offset_xy']))<.002 and abs(attempt.get('yaw_deg',0)-yaw)<5:
                raise ValueError('Identical failed grasp must not be repeated')
        self.pending.append({'candidate_id':f'code_grasp_{self.calls}','tool':'grasp_object','arm':'left',
                             'grasp_offset_xy':xy,'grasp_offset_z':z,'yaw_deg':yaw,'reason':str(reason)})

    def observe_object(self, azimuth_deg, elevation_deg, distance_m, reason, target_region='any'):
        from motion.wrist_camera import orbit_pose
        if self.observation['phase'] not in ('bootstrap','park_observer','inspect_grasp','explore'):raise ValueError('Observation requested outside capture phase')
        a,e,d=map(float,(azimuth_deg,elevation_deg,distance_m))
        hand,q,eye=orbit_pose(self.observation['focus_xyz'],a,e,d)
        previous=self.observation.get('previous_views',[])
        if previous and abs(float(previous[-1].get('holding_tilt_deg',0))-float(self.observation.get('holding_tilt_deg',0)))<5 and all(abs(float(previous[-1].get(k,999))-v)<tol for k,v,tol in
                [('azimuth_deg',a,5),('elevation_deg',e,5),('distance_m',d,.02)]):
            raise ValueError('Repeat view provides no new evidence; address the current verifier request')
        self.pending.append({'action_id':f'code_observe_{self.calls}','tool':'observe_object',
            'azimuth_deg':a,'elevation_deg':e,'distance_m':d,'reason':str(reason),'target_region':target_region,
            'holding_tilt_deg':self.observation.get('holding_tilt_deg',0),
            'holding_yaw_deg':self.observation.get('holding_yaw_deg',0),
            'hand_position':hand.tolist(),'hand_quaternion_wxyz':q.tolist(),'optical_position':eye.tolist()})

    def reorient_and_observe(self,tilt_deg,azimuth_deg,elevation_deg,distance_m,reason,yaw_deg=None,target_region='any'):
        if self.observation['phase']!='explore':raise ValueError('Reorientation requires an already verified grasp')
        tilt=float(tilt_deg)
        yaw=float(self.observation.get('holding_yaw_deg',0) if yaw_deg is None else yaw_deg)
        if not math.isfinite(yaw) or not -100<=yaw<=100:raise ValueError('Absolute holding yaw must be in [-100,100] degrees')
        if not math.isfinite(tilt) or not -90<=tilt<=75:raise ValueError('Absolute holding tilt must be in [-90,75] degrees; the physical path still requires IK, collision and visibility checks')
        if abs(tilt-float(self.observation.get('holding_tilt_deg',0)))<3 and abs(yaw-float(self.observation.get('holding_yaw_deg',0)))<3:raise ValueError('Holding orientation changes below 3 degrees should use observe_object')
        from motion.wrist_camera import orbit_pose
        a,e,d=map(float,(azimuth_deg,elevation_deg,distance_m))
        # Holding execution first lifts the focus to >=1.08 m. Validate the
        # requested camera against that future focus, not the lower lift-start
        # position; otherwise useful below-focus views are rejected too early.
        future_focus=list(self.observation['focus_xyz']);future_focus[2]=max(future_focus[2],1.08)
        orbit_pose(future_focus,a,e,d)
        self.pending.append({'action_id':f'code_reorient_{self.calls}','tool':'reorient_and_observe',
            'tilt_deg':tilt,'holding_tilt_deg':tilt,'holding_yaw_deg':yaw,'azimuth_deg':a,'elevation_deg':e,'distance_m':d,'reason':str(reason),'target_region':target_region})

    def move_wrist_camera(self, hand_position, reason):
        if self.observation.get('camera_mount')=='rigid':raise ValueError('Use observe_object to command a physical wrist pose')
        if self.observation['phase']!='explore':raise ValueError('Camera command outside capture phase')
        xyz=[float(v) for v in hand_position]
        if len(xyz)!=3 or not all(math.isfinite(v) and lo<=v<=hi for v,(lo,hi) in zip(xyz,[(.10,.50),(-.35,.35),(.98,1.32)])):
            raise ValueError('Camera hand target outside permitted workspace')
        current=self.observation['right_hand_xyz']
        if math.dist(xyz,current)>.24:raise ValueError('Camera target exceeds 0.24 m per-command displacement')
        self.pending.append({'candidate_id':f'code_view_{self.calls}','tool':'move_wrist_camera',
                             'camera_arm':'right','camera_position':xyz,'capture_after':True,'reason':str(reason)})

    def act(self, observation, image_paths):
        planning=observation.get('model_guided_reachable_views') or {}
        if observation.get('phase')=='explore' and planning.get('exploration_status')=='no_useful_candidate_in_bounded_search':
            raise ExplorationUnavailable('No checked useful path remains; expand the physical search or regrasp. Reconstruction is incomplete; no API retry was sent.')
        self.decisions+=1
        self.observation=observation;self.images=image_paths
        self.lmp._base_prompt=phase_prompt(self.full_prompt,observation.get('phase'))
        reuse_enabled=os.getenv('AGENT_REUSE_EXPLORATION_POLICY')=='1' and observation.get('phase')=='explore'
        if reuse_enabled:
            self.lmp._base_prompt+='\nWrite a reusable state-dependent exploration program. Read get_observation() on every invocation and choose from its CURRENT checked camera candidates and checked holding-turn options. Include BOTH observe_object and reorient_and_observe branches; take all pose arguments from the selected current candidate. Rank by current repair_priority_score when supplied. If no direct repair view exists, choose an overlapping bridge that advances toward the requested region. Do not bake in the current view number, object pose, candidate index or fixed angles. Exactly one primitive per invocation. The same program may run again on new measured observations without another API call; execution failures invalidate it.'
        if observation.get('motion_feedback'):self.reusable_code=None
        if observation.get('phase')=='explore' and observation.get('estimated_object_pose'):
            from motion.view_evidence import reorientation_hints,compact_policy_observation
            self.observation={**self.observation,'geometric_reorientation_hints':reorientation_hints(observation)}
            before=len(json.dumps(self.observation,ensure_ascii=False))
            self.observation=compact_policy_observation(self.observation)
            with (self.output/'policy_context.jsonl').open('a') as stream:
                stream.write(json.dumps({'phase':'explore','step':observation.get('step'),
                    'original_chars':before,'sent_observation_chars':len(json.dumps(self.observation,ensure_ascii=False)),
                    'full_search_saved_locally':True,'safety_checks_disabled':False})+'\n')
        for repair in range(5):
            self.pending=[];self.variable_vars.clear()
            from copy import deepcopy
            self.variable_vars.update(get_observation=lambda:deepcopy(self.observation),grasp_object=self.grasp_object,move_wrist_camera=self.move_wrist_camera,observe_object=self.observe_object,reorient_and_observe=self.reorient_and_observe)
            started=time.monotonic();steps=0
            def limit(frame,event,arg):
                nonlocal steps
                if 'Interactive_Demo.ipynb' in frame.f_code.co_filename or frame.f_code.co_filename in ('<string>', '<robot-policy>'):
                    steps+=1
                    if steps>12000:raise ValueError('Generated policy execution limit exceeded')
                return limit
            try:
                sys.settrace(limit)
                phase_code=self.phase_programs.get(observation.get('phase')) if repair==0 and not observation.get('motion_feedback') else None
                reused=bool(phase_code or (reuse_enabled and self.reusable_code and repair==0 and self.program_reuses<12))
                if reused:
                    self.ns['exec_safe'](phase_code or self.reusable_code,{**SAFE_BUILTINS,'math':math},self.variable_vars)
                else:
                    self.last_code=None
                    self.lmp('Choose and execute the next '+observation['phase']+' primitive from current measured evidence.',
                             context='# measured observation: '+json.dumps(self.observation,ensure_ascii=False))
                if len(self.pending)!=1:raise ValueError('Exactly one robot primitive is required')
                action={**self.pending[0],'policy_source':'code_as_policies_reused_program' if reused else 'code_as_policies_astra','api_error_type':None}
                if observation.get('phase')=='explore' and observation.get('estimated_object_pose'):
                    self.validate_observation_direction(action)
                if reused and not phase_code:self.program_reuses+=1
                elif reuse_enabled and self.last_code and reusable_exploration_program(self.last_code):
                    self.reusable_code=self.last_code;self.program_reuses=0
                with (self.output/'policy_execution.jsonl').open('a') as stream:stream.write(json.dumps({'call':self.calls,'decision':self.decisions,'action':action,'repair':repair,
                    'reused_program':reused,'phase_program_reused':bool(phase_code),'program_sha256':hashlib.sha256((phase_code or self.reusable_code or self.last_code or '').encode()).hexdigest()})+'\n')
                return action
            except (ValueError, SyntaxError, KeyError, NameError, TypeError, AssertionError) as exc:
                self.reusable_code=None
                rejection={'call':self.calls,'reason':str(exc)[:500],'rejected_primitive':self.pending[-1] if self.pending else None,
                    'instruction':'This measured validation overrides the verifier suggestion. Do not copy the rejected next_view again. Use current pose and geometric_reorientation_hints; physical paths are checked afterwards.'}
                self.observation={**self.observation,'policy_rejection':rejection}
                with (self.output/'policy_rejections.jsonl').open('a') as stream:stream.write(json.dumps(rejection)+'\n')
                print(f'[code-policy] program rejected ({type(exc).__name__}); requesting corrected policy',flush=True)
            finally:sys.settrace(None)
        raise PolicyValidationError('Code policy remained invalid after five feedback repairs')

    def validate_observation_direction(self,action):
        import numpy as np
        from motion.view_evidence import describe,pose_after_turn
        from motion.wrist_camera import orbit_pose
        pose=np.array(self.observation['estimated_object_pose']);focus=np.array(self.observation['focus_xyz'])
        if action['tool']=='reorient_and_observe':
            pose,focus=pose_after_turn(pose,focus,self.observation.get('holding_tilt_deg',0),
                self.observation.get('holding_yaw_deg',0),action['holding_tilt_deg'],action['holding_yaw_deg'])
        _,_,eye=orbit_pose(focus,action['azimuth_deg'],action['elevation_deg'],action['distance_m'])
        previous=self.observation.get('acquired_object_relative_views',[])
        evidence=describe(eye,pose,previous);action['predicted_view_evidence']=evidence
        if evidence['nearest_acquired_direction_deg'] is not None and evidence['nearest_acquired_direction_deg']<8:
            raise ValueError('Requested object-relative direction repeats acquired evidence within 8 degrees; change holding pose or camera direction')
        # Natural-language reasons include negation, historical failures and
        # intermediate bridge views. They cannot define a control constraint.
        region=action.get('target_region','any')
        if region not in ('any','initial_minus_z'):raise ValueError('Unknown structured target_region')
        initial_negative_z=region=='initial_minus_z'
        evidence['initial_negative_z_explicitly_requested']=bool(initial_negative_z)
        if initial_negative_z and evidence['back_facing_cosine']<0:
            raise ValueError('This requested view faces the initial FRONT (+Z) hemisphere after current holding yaw/tilt, contradicting the explicitly requested initial -Z region. Use estimated_object_pose and view_evidence; semantic backs of other surfaces have different normals.')
