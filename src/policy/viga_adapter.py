"""Reuse VIGA's upstream agent loops and Executor with local I/O adapters.

Upstream files are unmodified, pinned in vendor/VIGA. The task prompt, calibrated
render wrapper, tool transport, and Astra Responses compatibility are local.
"""
from __future__ import annotations
import ast
import asyncio
import copy
import hashlib
import importlib
import json
import os
from pathlib import Path
import subprocess
import shutil
import sys
import time
import types
from runtime.response_protocol import normalize_response, ResponseServiceError, wait_for_service_retry, service_attempts, service_retry_exhausted, is_transient_service_error

ROOT = Path(__file__).resolve().parents[2]
UPSTREAM = ROOT / 'vendor/VIGA'
PINNED_COMMIT = '69cb8ef0651bf68124815682df4a0f8e8b57c141'
BLENDER = Path(os.environ.get('BLENDER_BIN','/share/personal/xiangzishang/omnisugar/software/blender-4.5.3-linux-x64/blender'))
ASSET_FILES=('mesh.obj','mesh.mtl','mesh.ply','mesh.glb','texture.png','texture_report.json','scene.blend','checkpoint_state.json','editable_geometry.npz','render_protocol.json','completion_adoption.json','observed_texture_refresh.json','measured_planar_adoption.json')


def initial_scene_contract(calibration):
    """Match the renderer's retained/measurement/empty precedence explicitly."""
    if calibration.get('retained_scene'):
        return 'Initial execution loads the supplied retained accepted Blender scene. Inspect its inventory, then edit incrementally.'
    if calibration.get('measurement_mesh'):
        return 'Initial execution loads the supplied measurement mesh. It is not a pre-existing semantic part graph.'
    return ('Initial execution starts from an EMPTY scene: zero target meshes, no retained asset and no measurement initializer. '
        'Create the complete first named-part model from the supplied RGB and estimated camera/scale evidence. '
        'scene_edit_mode=incremental describes later accepted executions, not an existing initial asset. '
        'After a rejected first construction there is still no accepted scene; submit a complete corrected construction.')


def configure_appearance(calibration: dict) -> None:
    """Use editable authored appearance by default; projection is an ablation.

    RGB remains reference evidence in either mode. Reprojecting it after every
    program silently overwrites visible material edits, so entry points must
    share this choice instead of hard-coding observed_rgb independently.
    Explicit saved calibration takes precedence for reproducible replays.
    """
    mode=calibration.get('appearance_mode',os.getenv('VIGA_APPEARANCE_MODE','authored'))
    if mode=='authored_materials':mode='authored'  # Older raw-wrist protocol.
    if mode not in ('authored','observed_rgb'):raise ValueError('Unknown VIGA appearance mode')
    calibration['appearance_mode']=mode
    calibration.setdefault('audit_render_mode','native_lit' if mode=='authored' else 'portable_base_color')
    if calibration['audit_render_mode'] not in ('native_lit','portable_base_color'):
        raise ValueError('Unknown audit render mode')
    calibration.setdefault('scene_edit_mode','incremental' if mode=='authored' else 'complete_program')
    calibration.setdefault('texture_quality',os.getenv('OBSERVED_TEXTURE_QUALITY','adaptive_clean'))
    calibration['appearance_contract']={
        'owner':'agent_materials' if mode=='authored' else 'RGB_projection_ablation',
        'post_edit_RGB_overwrite':mode=='observed_rgb',
        'audit_render_mode':calibration['audit_render_mode'],
        'instruction':('Edit the retained Blender materials and UV/procedural color. Acquired RGB is visual evidence; it will NOT be projected over your edits. Unknown regions may use explicitly inferred appearance. Export bakes base color, not complete BRDF.' if mode=='authored' else
            'Explicit RGB-projection ablation: visible sampled texels overwrite authored colors after every edit. Material edits only control unprojected regions; do not interpret repeated projected errors as an inability to write a material.'),
        'GT_read':False}


def appearance_support(texture: dict,calibration: dict) -> dict:
    """Projection assignments are not evidence coverage of an authored asset."""
    projected=texture.get('RGB_reprojected') is not False and texture.get('mode')!='authored_base_color_baked_for_portable_export'
    robots=texture.get('robot_occlusion',[])
    return {'appearance_mode':calibration.get('appearance_mode'),
        'RGB_reprojected':projected,
        'observed_texture_texel_fraction':texture.get('observed_texel_fraction') if projected else None,
        'rear_unknown_texture_texel_fraction':texture.get('rear_unknown_texel_fraction') if projected else None,
        'held_without_independent_pose_validation_texel_fraction':texture.get('held_without_independent_pose_validation_texel_fraction') if projected else None,
        'rear_held_without_independent_pose_validation_texel_fraction':texture.get('rear_held_without_independent_pose_validation_texel_fraction') if projected else None,
        'texture_projection_method':texture.get('source_weighting') if projected else None,
        'inferred_material_support':({'inferred_texel_fraction':texture['inferred_material'].get('inferred_texel_fraction'),
            'scope':'Explicit material continuation, not additional RGB coverage or proof of target texture.'} if projected and texture.get('inferred_material') else None),
        'known_robot_occlusion':({'views_with_state':sum('tested' in r for r in robots),'views_total':len(robots),
            'blocked_ray_queries':sum(r.get('blocked',0) for r in robots),
            'scope':'Known hand/finger CAD only. Counts include repeated face/texel queries, not unique pixels or surface coverage. Excluded RGB is unknown, not background; other regions may still contain unmodeled robot occlusion.'} if projected and robots else None),
        'rgb_surface_support':calibration.get('measurement_mesh',{}).get('rgb_surface_support'),
        'scope':('Projection assignments are uncertain proxies, not GT completeness or correct texture. Inspect calibrated RGB and current appearance.' if projected else
            'Authored appearance is baked for export without RGB projection. Null projection coverage does NOT mean the target was unobserved. Determine observed/inferred regions from the supplied RGB and part audit; do not request more photos because this export did not reproject RGB.')}


def load_upstream():
    provenance=json.loads((UPSTREAM/'provenance.json').read_text())
    if provenance['commit']!=PINNED_COMMIT:raise RuntimeError('VIGA revision differs from the reviewed commit')
    for filename,digest in provenance['files_sha256'].items():
        path=UPSTREAM/filename
        if not path.is_file() or hashlib.sha256(path.read_bytes()).hexdigest()!=digest:
            raise RuntimeError('Pinned VIGA source integrity check failed: '+filename)
    sys.path[:0] = [str(UPSTREAM),str(UPSTREAM/'tools/blender')]
    # Upstream expects untracked machine-local configuration modules. Supply
    # empty placeholders in memory; actual credentials go only to OpenAI client.
    api = types.ModuleType('utils._api_keys')
    for name in ('CLAUDE_API_KEY','CLAUDE_BASE_URL','GEMINI_API_KEY','GEMINI_BASE_URL',
                 'MESHY_API_KEY','OPENAI_API_KEY','OPENAI_BASE_URL','QWEN_BASE_URL','VA_API_KEY'):
        setattr(api,name,'')
    sys.modules['utils._api_keys'] = api
    paths = types.ModuleType('utils._path'); paths.path_to_cmd = {}
    sys.modules['utils._path'] = paths
    previous = Path.cwd()
    try:
        # Upstream prompt modules open their text resources relative to CWD.
        os.chdir(UPSTREAM)
        return (importlib.import_module('agents.generator'),importlib.import_module('agents.verifier'),
                importlib.import_module('tools.blender.exec'))
    finally:
        os.chdir(previous)


def response_prefix_signature(items):
    return hashlib.sha256(json.dumps(items,sort_keys=True,separators=(',',':')).encode()).hexdigest()


def replayable_output(items):
    """Remove SDK parsing helpers; preserve wire items, phases and reasoning.

    ParsedResponseFunctionToolCall adds parsed_arguments locally. It is not an
    input API field and some compatible endpoints reject it with HTTP 400.
    """
    result=copy.deepcopy(items)
    for item in result:
        item.pop('parsed_arguments',None)
        for part in item.get('content') or []:
            if isinstance(part,dict):part.pop('parsed',None)
    return result


def to_responses_input(messages: list[dict], reasoning: dict, completed=None, diagnostics=None) -> list[dict]:
    output = []
    for message in messages:
        role = message['role']; content = message.get('content')
        if role == 'tool':
            if not isinstance(content,str):
                content = '\n'.join(part.get('text','') for part in content or [])
            output.append({'type':'function_call_output','call_id':message['tool_call_id'],'output':content})
            continue
        calls = message.get('tool_calls',[])
        cached=(completed or {}).get(calls[0]['id']) if len(calls)==1 else None
        if cached:
            original=[item for item in cached['output'] if item.get('type')=='function_call']
            same_call=(len(original)==1 and original[0]['call_id']==calls[0]['id']
                and original[0]['name']==calls[0]['function']['name']
                and original[0]['arguments']==calls[0]['function']['arguments'])
            if same_call:
                intact=cached['input_signature']==response_prefix_signature(output)
                # The upstream wrapper can replace old render/context messages.
                # Preserve all original output items and message phases in order
                # for an intact prefix; never replay encrypted reasoning against
                # a changed causal prefix. Keep ordinary messages/tool calls.
                items=replayable_output(cached['output'])
                n=sum(item.get('type')=='reasoning' for item in items)
                if not intact:items=[item for item in items if item.get('type')!='reasoning']
                if diagnostics is not None:
                    key='reasoning_items_preserved' if intact else 'reasoning_items_omitted_changed_prefix'
                    diagnostics[key]=diagnostics.get(key,0)+n
                output.extend(items)
                continue
        if content:
            if isinstance(content,str):
                parts = [{'type':'output_text' if role=='assistant' else 'input_text','text':content}]
            else:
                parts = []
                for part in content:
                    if part['type']=='image_url':
                        parts.append({'type':'input_image','image_url':part['image_url']['url']})
                    elif part['type']=='text':
                        parts.append({'type':'output_text' if role=='assistant' else 'input_text','text':part['text']})
            output.append({'role':role,'content':parts})
        for call in calls:
            if call['id'] not in (completed or {}):output.extend(reasoning.get(call['id'],[]))
            output.append({'type':'function_call','call_id':call['id'],
                           'name':call['function']['name'],'arguments':call['function']['arguments']})
    return output


class AstraResponses:
    def __init__(self, output: Path, max_calls: int | None = None, reasoning_effort: str = 'high'):
        self.output=output; self.calls=0; self.max_calls=max_calls; self.reasoning={};self.completed={}
        self.reasoning_effort=reasoning_effort

    @staticmethod
    def _send(client,request,use_stream,progress,transport_record,attempt,request_start):
        if not use_stream:return client.responses.create(**request)
        from runtime.response_stream import terminal_response
        def received(event_type):
            progress['stream_events']+=1
            progress['stream_event_types'][event_type]=progress['stream_event_types'].get(event_type,0)+1
            if progress['stream_events']==1:
                progress['first_stream_event_s']=time.monotonic()-request_start
                transport_record({'attempt':attempt+1,'status':'stream_started',**progress})
        return terminal_response(client,request,received)

    def call(self, role: str, client, args: dict, num_candidates: int):
        if num_candidates != 1:
            raise ValueError('This adapter uses one candidate per generation round')
        limit=self.max_calls if self.max_calls is not None else (None if args['model']=='gpt-5.6-sol' else 24)
        if limit is not None and self.calls >= limit:
            raise RuntimeError('Configured API call budget exhausted')
        self.calls += 1
        schemas=[]
        for tool in args.get('tools',[]):
            function=copy.deepcopy(tool['function'])
            function['parameters']['additionalProperties']=False
            schemas.append({'type':'function',**function,'strict':True})
        start=time.monotonic()
        from policy.visual_context import compact_visual_history
        messages,omitted_images=compact_visual_history(args['messages'])
        event={'call':self.calls,'role':role,'model':args['model'],'reasoning_effort':self.reasoning_effort,
               'image_count':sum(part.get('type')=='image_url' for msg in args['messages']
                                 if isinstance(msg.get('content'),list) for part in msg['content'])}
        event.update(historical_images_omitted=omitted_images,sent_image_count=event['image_count']-omitted_images)
        use_stream=os.getenv('VIGA_RESPONSE_STREAM','0')=='1'
        event['transport_mode']='responses_SSE_terminal_only' if use_stream else 'responses_JSON'
        def transport_record(row):
            # Persist retries even if an unbounded service wait is later stopped.
            with (self.output/'viga_transport.jsonl').open('a') as log:
                log.write(json.dumps({'call':self.calls,'role':role,'model':args['model'],
                    'transport_mode':event['transport_mode'],**row})+'\n')
        try:
            event['transport_attempts']=[]
            for attempt in service_attempts():
                request_start=time.monotonic()
                progress={'stream_events':0,'stream_event_types':{}}
                transport_record({'attempt':attempt+1,'status':'started','elapsed_s':time.monotonic()-start})
                try:
                    replay={}
                    request=dict(model=args['model'],reasoning={'effort':self.reasoning_effort},
                               input=to_responses_input(messages,self.reasoning,self.completed,replay),tools=schemas,
                               tool_choice='required',parallel_tool_calls=False,store=False,
                               include=['reasoning.encrypted_content'])
                    event['response_replay']=replay
                    from runtime.request_audit import write_request_audit
                    write_request_audit(self.output,role,self.calls,attempt+1,request)
                    from runtime.request_budget import RequestReservation
                    reservation=RequestReservation(self.output,role,request)
                    with reservation:
                        response=self._send(client,request,use_stream,progress,transport_record,attempt,request_start)
                        reservation.record(response)
                    # Compatible gateways may wrap a failed SSE stream in output_text.
                    if hasattr(response,'model_dump'):
                        payload=normalize_response(response.model_dump(exclude_none=True))
                        from openai.types.responses import Response
                        response=Response.model_validate(payload)
                    event['transport_attempts'].append({'status':'received','elapsed_s':time.monotonic()-request_start,**progress})
                    transport_record({'attempt':attempt+1,**event['transport_attempts'][-1]})
                    break
                except Exception as exc:
                    status=getattr(exc,'status_code',None)
                    transient=is_transient_service_error(exc)
                    event['transport_attempts'].append({'status':'failed','error_type':type(exc).__name__,
                        'cause_type':type(exc.__cause__).__name__ if exc.__cause__ else None,
                        'http_status':status,'elapsed_s':time.monotonic()-request_start,**progress})
                    if isinstance(exc,ResponseServiceError):event['transport_attempts'][-1].update(exc.diagnostic())
                    transport_record({'attempt':attempt+1,**event['transport_attempts'][-1]})
                    if not transient or service_retry_exhausted(attempt):raise
                    print(f'[api] transient transport failure {type(exc).__name__}; retry {attempt+1} while physics stays paused',flush=True)
                    wait_for_service_retry(exc,attempt)
            calls=[item for item in response.output if item.type=='function_call']
            event.update(response_model=response.model,response_id=response.id,
                         tool_names=[item.name for item in calls],
                         usage=response.usage.model_dump() if response.usage else None)
            if len(calls)!=1:
                raise ValueError('Expected exactly one function call')
            call=calls[0]
            if call.name not in {tool['name'] for tool in schemas}:
                raise ValueError('Response selected an unregistered tool')
            json.loads(call.arguments)
            self.reasoning[call.call_id]=[item.model_dump(exclude_none=True) for item in response.output if item.type=='reasoning']
            self.completed[call.call_id]={'input_signature':response_prefix_signature(request['input']),
                'output':[item.model_dump(exclude_none=True) for item in response.output]}
            from openai.types.chat import ChatCompletionMessage
            message=ChatCompletionMessage(role='assistant',content=response.output_text or '',
                    tool_calls=[{'id':call.call_id,'type':'function','function':{'name':call.name,'arguments':call.arguments}}])
            event['status']='valid_tool_call'
            return [types.SimpleNamespace(choices=[types.SimpleNamespace(message=message)])]
        except Exception as exc:
            event.update(status='failed',error_type=type(exc).__name__,http_status=getattr(exc,'status_code',None),
                         cause_type=type(exc.__cause__).__name__ if exc.__cause__ else None)
            if getattr(exc,'status_code',None) is not None:
                from runtime.response_protocol import http_error_diagnostic
                event['diagnostic']=http_error_diagnostic(exc)
            # Never serialize SDK exception text, request headers, or keys.
            from runtime.request_budget import BudgetExceeded
            if isinstance(exc,BudgetExceeded):raise
            raise RuntimeError(f"Model request failed ({event['error_type']}, HTTP {event['http_status']})") from None
        finally:
            event['elapsed_s']=time.monotonic()-start
            with (self.output/'viga_api.jsonl').open('a') as stream:stream.write(json.dumps(event)+'\n')


def validate_scene_code(code: str) -> None:
    """Limit the modeling tool to scene construction; not an OS security sandbox."""
    tree=ast.parse(code)
    allowed={'bpy','bmesh','math','mathutils','random','numpy'}
    forbidden={'open','eval','exec','compile','__import__','getattr','setattr','globals','locals','vars','input'}
    for node in ast.walk(tree):
        if isinstance(node,(ast.Import,ast.ImportFrom)):
            names=[alias.name.split('.')[0] for alias in node.names] if isinstance(node,ast.Import) else [str(node.module).split('.')[0]]
            if any(name not in allowed for name in names):raise ValueError('Allowed scene imports: bpy, bmesh, math, mathutils, random, numpy')
        if isinstance(node,ast.Name) and node.id in forbidden:raise ValueError('File/process operations are not part of the modeling tool')
        if isinstance(node,ast.Attribute) and (node.attr.startswith('__') or node.attr in {'load','write','save','filepath','libraries','wm','render'}):
            raise ValueError('The wrapper owns file loading, exporting and rendering')


def tool_schema(name: str, description: str, fields: dict) -> dict:
    return {'type':'function','function':{'name':name,'description':description,
           'parameters':{'type':'object','properties':fields,'required':list(fields),'additionalProperties':False}}}


async def run_viga(output: Path, calibration: dict, *, key: str, endpoint: str,
                   model: str | None=None, reasoning_effort: str | None=None, rounds: int=6, transport=None, seed_code: str | None=None,
                   online_context: dict | None=None, resume_memory: list | None=None, replay_code: str | None=None,
                   resume_session: dict | None=None):
    import numpy as np
    from harness.authentication import authentication_mode, harness_config
    auth_mode=authentication_mode()
    config=harness_config(auth_mode,'reconstruction')
    verifier_inspections=int(os.getenv('VIGA_VERIFIER_EXTRA_INSPECTIONS','2'))
    if verifier_inspections not in (0,1,2):raise ValueError('Verifier extra inspections must be 0, 1 or 2')
    model=model or config.model
    reasoning_effort=reasoning_effort or config.reasoning_effort
    # Every modeling route needs current gray renders, including pure code and
    # wiring fixtures; otherwise textures can conceal geometry errors.
    calibration['geometry_diagnostics']=True
    calibration.setdefault('solid_tools',True)
    calibration.setdefault('constant_color_fastpath',True)
    calibration['independent_gray_review_enabled']=bool(online_context and os.getenv('VIGA_INDEPENDENT_GRAY_REVIEW','0')=='1')
    calibration['verifier_extra_inspections']=verifier_inspections
    (output/'inputs/cameras.json').write_text(json.dumps(calibration,indent=2))
    generator_module,verifier_module,executor_module=load_upstream()
    from agents.prompt_builder import PromptBuilder
    from utils.common import get_image_base64
    from policy.visual_context import model_context_image,current_render_panels
    from policy.verification_evidence import observation_signature
    current_observations=observation_signature(output,calibration)
    from openai import OpenAI
    from policy.account_tool_transport import CodexToolTransport
    transport=transport or (CodexToolTransport(output,reasoning_effort=reasoning_effort)
        if auth_mode=='chatgpt' else AstraResponses(output,reasoning_effort=reasoning_effort))
    # Preserve upstream run/update-memory methods. Prompts, executor, tools and
    # verifier evidence are also adapted below; this is not an I/O-only port.
    generator_module.get_model_response=lambda c,a,n: transport.call('generator',c,a,n)
    verifier_module.get_model_response=lambda c,a,n: transport.call('verifier',c,a,n)
    factory=lambda **kw:OpenAI(**kw,max_retries=0,timeout=float(os.getenv('VIGA_API_TIMEOUT','600')),
                              default_headers={'User-Agent':'active-reconstruction-agent/0.1'})
    if isinstance(transport,CodexToolTransport):
        # Upstream constructs a client, but every model call uses transport.call.
        # Avoid creating an API client or touching a credential in account mode.
        factory=lambda **kw:types.SimpleNamespace(authentication='chatgpt')
    generator_module.OpenAI=verifier_module.OpenAI=factory

    class CalibratedExecutor(executor_module.Executor):
        def _execute_blender(self, script_path, render_path=''):
            env={k:v for k,v in os.environ.items() if not any(word in k.upper() for word in ('KEY','TOKEN','SECRET','AUTH'))}
            # This host keeps the X11/OpenGL runtime libraries in its Isaac env.
            # Set their path only for the Blender subprocess.
            library_dir=os.environ.get('BLENDER_LIBRARY_PATH','/share/personal/xiangzishang/omnisugar/envs/isaac/lib')
            if library_dir and Path(library_dir).is_dir():env['LD_LIBRARY_PATH']=library_dir+os.pathsep+env.get('LD_LIBRARY_PATH','')
            command=[str(BLENDER),'--background','--factory-startup','--threads','4',
                     '--python-exit-code','2','--python',str(ROOT/'scripts/blender_viga_render.py'),
                     '--',script_path,render_path,str(output/'scene.blend'),str(output/'inputs/cameras.json')]
            audit=output/'edit_contract.json'
            if audit.exists():audit.unlink()
            try:
                proc=subprocess.run(command,cwd=output,env=env,capture_output=True,text=True,
                    timeout=600 if calibration.get('measurement_mesh') or calibration.get('retained_scene') else 180)
            except subprocess.TimeoutExpired:
                return False,[],'','Blender execution timed out'
            (output/'blender.log').write_text(proc.stdout+proc.stderr)
            if audit.exists():
                # Upstream removes the empty render directory on failures.
                destination=(Path(render_path)/'edit_contract.json' if proc.returncode==0
                             else Path(script_path).with_suffix('.contract.json'))
                shutil.copy2(audit,destination)
            images=sorted(str(p) for p in Path(render_path).glob('view_*.png'))
            from PIL import Image
            for path in images+sorted(str(p) for folder in ('geometry','grouping') for p in (Path(render_path)/folder).glob('view_*.png')):
                im=Image.open(path).convert('RGBA')
                im.getchannel('A').save(Path(path).with_name(Path(path).stem.replace('view_','alpha_')+'.png'))
                bg=Image.new('RGBA',im.size,'white');bg.alpha_composite(im);bg.convert('RGB').save(path)
            return proc.returncode==0 and bool(images),images,proc.stdout[-4000:],proc.stderr[-2000:]

    executor=CalibratedExecutor(str(BLENDER),'',str(ROOT/'scripts/blender_viga_render.py'),
                               str(output/'scripts'),str(output/'renders'),str(output/'scene.blend'))
    # Keep prior diagnostic renders on recovery. Upstream assumes an empty
    # flat render directory; our gray-render subdirectories are not disposable
    # files, and restarting at execution 1 would destroy the prior checkpoint.
    executor.count=max([0]+[int(p.stem) for p in (output/'scripts').glob('*.py') if p.stem.isdigit()])
    session={'latest_images':[],'verifications':[],'ended':False,'successful_executions':0,
             'accepted_score':None,'accepted_execution':None,'accepted_pending_part_fits':[],'checkpoint_history':[]}
    session['grouping_requested']=bool(calibration.get('measured_partition_requested'))
    if resume_session is not None:
        if online_context or replay_code or not resume_memory:raise ValueError('Checkpoint continuation requires frozen-input memory')
        session.update(copy.deepcopy(resume_session))
    def grouping_context(include_images=True):
        if not session['grouping_requested'] or not session['latest_images']:return []
        folder=Path(session['latest_images'][0]).parent/'grouping'
        legend=json.loads((folder/'legend.json').read_text())
        content=[{'type':'text','text':'CURRENT COMPONENT MEMBERSHIP (display colors only, not observed material). Legend: '+json.dumps(legend)}]
        if inventory:
            from geometry.feature_membership import inspect_feature_membership,membership_for_model
            report=inspect_feature_membership(output/'editable_geometry.npz',calibration,inventory,folder/'feature_hits.json')
            content.append({'type':'text','text':'RGB FEATURE TO CURRENT OBJECT RAY AUDIT: '+json.dumps(membership_for_model(report),separators=(',',':'))})
        if not include_images:return content
        for view in calibration['views']:
            content.extend([{'type':'text','text':f"Current predicted component membership, calibrated view {view['id']}"},
                {'type':'image_url','image_url':{'url':get_image_base64(str(folder/f"view_{view['id']}.png"))}}])
        return content
    def candidate_geometry_context():
        if not calibration.get('novel_geometry_audit') or not session['latest_images']:return []
        from PIL import Image,ImageDraw
        import trimesh
        folder=Path(session['latest_images'][0]).parent/'novel_geometry'
        tags=('pos_x','neg_x','pos_y','neg_y','pos_z','neg_z')
        sheet=Image.new('RGB',(1536,1088),'white');draw=ImageDraw.Draw(sheet)
        for i,tag in enumerate(tags):
            im=Image.open(folder/(tag+'.png')).convert('RGBA')
            x=(i%3)*512;y=(i//3)*544
            draw.text((x+8,y+8),'CANDIDATE ONLY: '+tag,fill='black');sheet.paste(im,(x,y+32),im)
        path=folder/'overview.jpg';sheet.save(path,quality=90)
        mesh=trimesh.load(output/'mesh.ply',force='mesh',process=True)
        _,counts=np.unique(mesh.edges_unique_inverse,return_counts=True)
        report=dict(boundary_edges=int((counts==1).sum()),nonmanifold_edges=int((counts>2).sum()),
            watertight=bool(mesh.is_watertight),GT_read=False,
            scope='Generated surface topology, not observed truth. Thin single sheets may legitimately have boundaries. Inspect large torn/truncated surfaces and whether declared inferred fills actually exist.')
        measured=output/'measurement_points.npz'
        if calibration.get('measurement_mesh',{}).get('sensor_depth_used') and measured.exists():
            from policy.verification_evidence import directional_measurement_support
            with np.load(measured,allow_pickle=False) as samples:
                report['acquired_depth_support']=directional_measurement_support(mesh,samples['xyz'])
        (folder/'topology.json').write_text(json.dumps(report,indent=2))
        return [{'type':'text','text':'Candidate-only six-direction structural overview. These are NOT acquired views, NOT target images, and must NOT be cited as RGB evidence. Check whether the asset actually contains a plausible continuous exterior, including declared inferred regions. Merely naming hidden patches does not fill holes. Planarity alone is not a defect: inspect acquired depth support and original observations before proposing rounded geometry. Never replace measured flat shape solely with a generic object prior. Unknown true shape remains unknown; identify actual tears and choose edit or acquisition from available evidence. Topology: '+json.dumps(report)},
                {'type':'image_url','image_url':{'url':get_image_base64(str(path))}}]
    def restore_accepted_asset():
        if session['accepted_execution'] is None:return
        previous=output/'renders'/str(session['accepted_execution'])
        for name in ASSET_FILES:
            if (previous/name).exists():shutil.copy2(previous/name,output/name)
            else:(output/name).unlink(missing_ok=True)
        (output/'.candidate_scene.blend').unlink(missing_ok=True)
        (output/'.candidate_editable_geometry.npz').unlink(missing_ok=True)
    def current_contract():
        from policy.geometry_feedback import edit_contract,carried_edit_contract,grouping_contract
        if calibration.get('measured_partition_requested'):
            return grouping_contract()
        previous=(online_context or {}).get('previous_model_feedback') or (online_context or {}).get('last_completed_source_feedback')
        if session['verifications']:
            feedback=session['verifications'][-1]
            choice=session.get('selected_edit_domain')
            if choice:
                feedback={**feedback,'next_edit_domain':choice['domain']}
            return edit_contract(feedback)
        return carried_edit_contract(previous,current_observations)
    session['conflicting_RGB_evidence']=bool(calibration.get('measurement_mesh',{}).get('conflicting_RGB_evidence'))
    rgb_support_points=None
    if calibration.get('_rgb_surface_evidence') or calibration.get('_measurement_io',{}).get('mvs'):
        from motion.view_evidence import correspondence_support
        point_path,provenance=correspondence_support(output)
        if point_path is None:raise ValueError('Cannot validate RGB checkpoint support: '+provenance.get('reason','missing acquired fusion'))
        with np.load(point_path,allow_pickle=False) as cloud:rgb_support_points=cloud['xyz']
        session['RGB_support_provenance']=provenance
    coordinate_guides = None
    if calibration.get('coordinate_guides'):
        from geometry.coordinate_guides import write_coordinate_guides
        coordinate_guides = write_coordinate_guides(output, calibration)
    plane_guides=None
    if calibration.get('plane_guides'):
        from geometry.plane_guides import write_plane_guides
        plane_guides=write_plane_guides(output,calibration)
    inventory = None
    if calibration.get('observation_inventory'):
        if not online_context:
            raise ValueError('Observation inventory requires structured current-geometry verification')
        from policy.observation_inventory import request_inventory
        inventory = await asyncio.to_thread(request_inventory, output, calibration, model, transport,
                                            factory(api_key=key, base_url=endpoint))

    class ObjectPromptBuilder(PromptBuilder):
        def build_memory(self,memory):
            messages=super().build_memory(memory)
            if getattr(self,'agent_role',None)!='generator' or not session['latest_images']:return messages
            # Fixed references stay in the first user message. Rebuild the
            # generated context from accepted state EVERY request, including
            # after numerical rejection or a non-rendering tool call. Do not
            # retain a cached initial gray mesh or spend images on old renders.
            messages=copy.deepcopy(messages)
            # Old imported object transforms become stale after the first edit.
            # The complete current inventory below supersedes this duplicate.
            for message in messages:
                if isinstance(message.get('content'),list):
                    message['content']=[part for part in message['content'] if not
                        (part.get('type')=='text' and part.get('text','').startswith('Restored editable asset objects (stable names'))]
            for message in messages[2:]:
                if isinstance(message.get('content'),list):
                    message['content']=[part for part in message['content'] if part.get('type')!='image_url']
            from policy.visual_context import compact_generator_text,archive_completed_cycles,archive_initial_checkpoint_context,acquired_inspection_context,appearance_pair_context
            messages=archive_completed_cycles(compact_generator_text(archive_initial_checkpoint_context(messages)))
            content=[{'type':'text','text':'CURRENT ACCEPTED ASSET, execution '+str(session['accepted_execution'])+
                '. The following panels replace ALL historical generated images. Left: current appearance. Right: current geometry only. Both have the same calibrated camera and original pixel scale. Compare to the fixed acquired RGB; do not treat the two panels as one camera image. Current edit contract: '+json.dumps(current_contract())}]
            content.extend(acquired_inspection_context(memory))
            scene=output/'scene.blend'
            content.extend(appearance_pair_context(memory,hashlib.sha256(scene.read_bytes()).hexdigest() if scene.is_file() else None))
            state=output/'checkpoint_state.json'
            if state.exists():
                from policy.visual_context import checkpoint_for_model
                content.append({'type':'text','text':'Current editable object/material inventory (losslessly grouped): '+json.dumps(checkpoint_for_model(json.loads(state.read_text())),separators=(',',':'))})
            protocol=output/'render_protocol.json'
            if protocol.exists():
                content.append({'type':'text','text':'Actual current render/material response: '+protocol.read_text()})
            for view,path in zip(calibration['views'],current_render_panels(calibration['views'],session['latest_images'])):
                content.extend([{'type':'text','text':f"CURRENT accepted paired render for calibrated view {view['id']}"},
                    {'type':'image_url','image_url':{'url':get_image_base64(path)}}])
            content.extend(grouping_context())
            content.extend(candidate_geometry_context())
            messages.append({'role':'user','content':content})
            return messages

        def build_prompt(self,agent_type,prompt_type,prompts=None):
            self.agent_role=agent_type
            if prompt_type=='user':
                if agent_type!='verifier':return self._build_user_prompt(prompts)
                # Upstream user prompts disclose generator code/claims and
                # include only textured execution images. Its system prompt is
                # cached, so geometry images embedded there become stale.
                # Give this verifier the CURRENT accepted renders, paired with
                # observations, without the generator's claimed edits.
                content=[{'type':'text','text':'Current execution geometry audit. Generator code, claimed edits and previous acceptance are withheld. Judge the images below independently; report visible relief signs and openings separately from unknown surfaces.'}]
                protocol=output/'render_protocol.json'
                if protocol.exists():
                    content.append({'type':'text','text':'Renderer-measured appearance protocol (not a quality verdict): '+protocol.read_text()})
                from policy.edit_diagnostics import operation_diagnostics
                diagnostics=operation_diagnostics(output)
                if diagnostics['operations']:
                    content.append({'type':'text','text':'Trusted numerical edit attempts: '+json.dumps(diagnostics)})
                if inventory:
                    content.append({'type':'text','text':'Independent observation-only inventory: '+json.dumps(inventory)+
                        '\nReturn inventory_checks for EVERY feature_id, separately, using the current gray images. Compare each to its cited clean source views. A missing relief feature is not matched merely because the textured image looks similar. Ambiguous through-depth does not erase visible relief. You may dispute an observation hypothesis with specific RGB evidence; never omit it. These hypotheses are not truth.'})
                if session.get('inventory_geometry'):
                    report=session['inventory_geometry']
                    content.append({'type':'text','text':'Local candidate geometry, independent of projected color: '+json.dumps(report)+
                        '\nInspect the paired crops. A numerically flat candidate patch cannot be described as a modeled recess or protrusion. A nonflat patch only means this particular contradiction was not established. Check region localization and keep ambiguous RGB interpretation explicit.'})
                    for feature in report['features']:
                        for row in feature['views']:
                            if row.get('image'):
                                content.extend([{'type':'text','text':f"Local observed/gray comparison for {feature['feature_id']} in view {row['view_id']}; enlarged original pixels, no new measurement."},
                                    {'type':'image_url','image_url':{'url':get_image_base64(row['image'])}}])
                from policy.verification_evidence import accepted_checkpoint_guard
                current_guard=accepted_checkpoint_guard(session['checkpoint_history'],session['accepted_execution'])
                if current_guard is not None:
                    content.append({'type':'text','text':'Current ACCEPTED execution numerical guard (not a quality pass): '+json.dumps(current_guard)})
                if session.get('rgb_surface_residual'):
                    content.append({'type':'text','text':'Current generated-surface residuals against acquired RGB stereo (not sensor depth or GT): '+json.dumps(session['rgb_surface_residual'])})
                if session.get('silhouette_evidence'):
                    evidence=session['silhouette_evidence']
                    content.append({'type':'text','text':'Current retained geometry versus clean RGB masks: '+json.dumps(evidence)})
                    for row in evidence['views']:
                        content.extend([{'type':'text','text':f"Localized silhouette disagreement in clean view {row['view_id']}. Check these regions against the original RGB before accepting visible geometry."},
                            {'type':'image_url','image_url':{'url':get_image_base64(row['image'])}}])
                for view,path in zip(calibration['views'],session['latest_images']):
                    content.extend([{'type':'text','text':f"Observed RGB view {view['id']} / {view.get('phase','held')}"},
                        {'type':'image_url','image_url':{'url':get_image_base64(str(output/'inputs'/view['image']))}}])
                    if view.get('raw_context'):
                        content.extend([{'type':'text','text':f"Raw RGB context for view {view['id']}: foreground masks are predictions, including in clean views. Check apparent apertures and mask borders against raw pixels; a potentially occluded silhouette is NOT necessarily the full target outline. A clipped feature alone does not establish an edge notch."},
                            {'type':'image_url','image_url':{'url':get_image_base64(str(model_context_image(output,view,calibration)))}}])
                    content.extend([{'type':'text','text':f"Current generated textured view {view['id']}"},
                        {'type':'image_url','image_url':{'url':get_image_base64(str(path))}}])
                    geometry=Path(path).parent/'geometry'/Path(path).name
                    if geometry.exists():
                        panel_note=''
                        if session['grouping_requested']:
                            from policy.visual_context import geometry_membership_panel
                            geometry=geometry_membership_panel(geometry,Path(path).parent/'grouping'/Path(path).name,
                                Path(path).with_name('membership_geometry_'+Path(path).name),view['id'])
                            panel_note=' LEFT panel is gray geometry; RIGHT panel is component membership under the SAME camera, with display colors from the legend below. Each panel retains original pixel size; panel labels are not photographed evidence. Use original single-view coordinates for inspection tools. '
                        content.extend([{'type':'text','text':f"Current generated GEOMETRY ONLY view {view['id']}. "+panel_note+"Classify convex protrusion, concave recess, aperture or planar surface directly from this render."},
                            {'type':'image_url','image_url':{'url':get_image_base64(str(geometry))}}])
                for view in calibration.get('semantic_context_views',[]):
                    content.extend([{'type':'text','text':view['role']+' Use these raw pixels when reassessing prior assumptions. They do not authorize metric error/coverage claims or a numbered calibrated-view citation; put qualitative hypotheses and conflicts in your explanation.'},
                        {'type':'image_url','image_url':{'url':get_image_base64(str(output/'inputs'/view['image']))}}])
                content.extend(grouping_context(include_images=False))
                content.extend(candidate_geometry_context())
                return [{'role':'user','content':content}]
            shared=(ROOT/'prompts/reconstruction_shared.txt').read_text()
            system=shared+'\n'+(ROOT/f'prompts/reconstruction_{agent_type}.txt').read_text()
            system=calibration.get('base_prompts',{}).get(agent_type,system)
            if calibration.get('task_instruction'):system+='\nInput-specific contract: '+calibration['task_instruction']
            priority=os.getenv('VIGA_REPAIR_PRIORITY','auto')
            if priority not in ('auto','appearance'):raise ValueError('Unknown declared repair priority')
            if priority=='appearance':
                system+='\nDeclared task priority: repair the currently visible photographed APPEARANCE, using existing acquired evidence first. Obtain a fresh paired-view review, then select an appearance-only edit for a supported existing surface. Keep every geometry defect pending and do not mark the complete asset accepted unless all original checks actually pass. Only defer this appearance task when its region lacks a usable surface or correspondence, explaining the evidence. The photo regions and actual edit must be chosen by the Agent; no manual ROI is supplied.'
            if calibration.get('solid_tools') and agent_type=='generator':
                system+='\n'+(ROOT/'prompts/reconstruction_solid_tools.txt').read_text()
            if online_context:
                system+='\n'+(ROOT/'prompts/reconstruction_online.txt').read_text()
            if session['grouping_requested']:
                from policy.grouping_feedback import grouping_prompt
                system+='\n'+grouping_prompt(allow_hypotheses=calibration.get('component_hypotheses_requested',False))
            if agent_type=='generator':system+='\nCurrent edit contract: '+json.dumps(current_contract())
            if agent_type=='generator' and calibration.get('measured_completion_observations') and not session['grouping_requested']:
                system+='\nExisting-photograph repair: inspect_acquired_image retrieves any acquired record at native detail. '
                system+='inspect_appearance_pair compares a native acquired crop with the CURRENT accepted asset at that exact camera and crop. Use it to inspect thin markings and seams before an appearance edit, and again after editing; an old pair is invalid after the scene changes. '
                system+='For an APPEARANCE-only edit you may explicitly call refresh_observed_texture([exact_existing_mesh_names], selection="coherent") inside execute_and_evaluate. '
                system+='It preserves geometry and reprojects ALL currently accepted RGB-D records onto selected already-triangulated meshes, with measured-depth/visibility/robot vetoes. '
                system+='selection="projected_resolution" additionally selects frontal high-resolution measured texels from full acquired images; no manually selected regions. '
                system+='selection="global_coherent" applies bounded alpha-expansion to the same visible-source label energy after local optimization. It can reduce fragmented source switches while retaining every depth/mask/robot veto; it cannot correct wrong correspondence or missing photographs. '
                system+='For explicitly registered RGB-D records, selection="depth_coherent" lets supported held photographs compete with pregrasp photographs using projected resolution and registration confidence, without the legacy hard pregrasp-source preference. It retains the same depth, mask, self/robot visibility and colour-consensus checks. Evaluate the resulting pairs: freeing source choice does not guarantee a continuous marking or eliminate illumination differences. '
                system+='For a global coherent refresh, seam_leveling=True optionally fits bounded additive colour offsets from both photographs at the SAME visible shared 3D edges, and applies them only when held edge samples improve under the existing check. It does not fix geometric correspondence, fill unsupported texels or recover albedo. Inspect local markings and overall photo agreement afterwards. '
                system+='This is optional and can overwrite prior authored appearance on those meshes; compare the returned render before accepting. '
                system+='UV coordinates/layer names and material/image bindings are intentionally rebuilt; only geometry/transforms are locked. Do not assert unchanged UV or material inventory. propose_observed_texture returns a checked minimal program for your chosen source patches or global method, with metric texture density estimated from acquired depth/focal length. Equal 8-pixel tiles can undersample a large face and wash out a thin marking even when one correct photo is used. '
                system+='For a localized fine marking on an existing single-image atlas, native_photo_patch can retain original source pixels and all other used atlas pixels. It still requires inspected source choice, depth/mask/visibility support, low projective distortion and unused storage, and may leave unsupported faces unchanged. Check its resulting pair and boundaries; successful execution is not appearance acceptance. '
                system+='For a LOCAL marking, prefer one clear source rather than switching photographs across its stroke: optional source_patches=[{"observation_index":i,"roi_xyxy_1000":[x0,y0,x1,y1]}] restricts photo paint to up to four inspected acquired rectangles; use selection="coherent". '
                system+='These coordinates refer to full raw frames and the catalog, not review-view IDs. Outside supported photo-patch projections the existing appearance is retained (portable bake may resample it). '
                system+='If a global refresh leaves a local line/label broken, inspect a clear native source and test a LOCAL source patch before repeating that same global refresh. A synthetic noise field or invented text is not recovery of an observed marking. '
                system+='It does not recover intrinsic albedo, remove illumination, invent unseen markings, or repair geometry. Do not request extra photos solely because old texture was never refreshed. '
            (output/f'{agent_type}_prompt.txt').write_text(system)
            from policy.visual_context import calibration_for_model
            model_calibration=calibration_for_model(calibration)
            content=[{'type':'text','text':'Measured calibration: '+json.dumps(model_calibration)}]
            if agent_type=='generator':
                content.append({'type':'text','text':'INITIAL SCENE STATE: '+initial_scene_contract(calibration)})
            if agent_type=='generator' and calibration.get('measured_completion_observations'):
                from policy.acquired_image_tool import acquisition_catalog
                content.append({'type':'text','text':'All already acquired RGB-D records (observation_index is NOT review view_id): '+
                    json.dumps(acquisition_catalog(calibration),separators=(',',':'))+
                    '. inspect_acquired_image can retrieve native crops and measured local coordinates from ANY of these records. '
                    'Inspect existing clear mouth/marking/label/interface pixels before claiming missing evidence or guessing coordinates. '
                    'Do not count this retrieval as a new robot photograph.'})
            if online_context:
                visible_context={k:v for k,v in online_context.items() if agent_type!='verifier' or k!='previous_model_feedback'}
                content.append({'type':'text','text':'Online cycle: '+json.dumps(visible_context)})
            if agent_type=='generator' and session['latest_images']:
                content.append({'type':'text','text':'The CURRENT ACCEPTED ASSET message is rebuilt on each request with current textured/gray panels. Inspect that current shape before editing; source code and projected texture alone do not establish correct relief.'})
                if calibration.get('retained_scene') and (output/'state_import.json').exists():
                    imported=json.loads((output/'state_import.json').read_text())
                    content.append({'type':'text','text':'Restored checkpoint SHA256: '+imported['source_sha256']+
                        '. The complete CURRENT editable inventory is supplied with the current asset panels on every request.'})
            # The verifier receives every observed/current pair in its fresh
            # execution message above. Repeating the same source photos in a
            # cached initial message wastes tokens and can bias it toward old
            # render context. Generator references remain unchanged.
            for view in calibration['views'] if agent_type=='generator' else []:
                content += [{'type':'text','text':f"Target view {view['id']} / {view.get('phase','held')}"},
                            {'type':'image_url','image_url':{'url':get_image_base64(str(output/'inputs'/view['image']))}}]
                if view.get('raw_context'):
                    content += [{'type':'text','text':view.get('phase','held')+' raw RGB context; distinguish robot occlusion from target geometry'},
                                {'type':'image_url','image_url':{'url':get_image_base64(str(model_context_image(output,view,calibration)))}}]
            if seed_code and agent_type=='generator':
                content.append({'type':'text','text':'Previous agent-generated checkpoint from earlier observations (not ground truth). Update with the new RGB evidence while preserving already supported geometry:\n'+seed_code})
            if agent_type=='generator':
                for view in calibration.get('semantic_context_views',[]):
                    content.extend([{'type':'text','text':view['role']},
                        {'type':'image_url','image_url':{'url':get_image_base64(str(output/'inputs'/view['image']))}}])
            if agent_type=='generator' and coordinate_guides:
                content.append({'type':'text','text':'Coordinate interpretation aid: '+coordinate_guides['scope']})
                for guide in coordinate_guides['views']:
                    content.extend([{'type':'text','text':json.dumps({k:v for k,v in guide.items() if k!='image'})},
                        {'type':'image_url','image_url':{'url':get_image_base64(guide['image'])}}])
            if agent_type=='generator' and plane_guides:
                content.append({'type':'text','text':'RGB-derived plane association aid: '+plane_guides['scope']})
                for guide in plane_guides['views']:
                    content.extend([{'type':'text','text':json.dumps({k:v for k,v in guide.items() if k!='image'})},
                        {'type':'image_url','image_url':{'url':get_image_base64(guide['image'])}}])
            if agent_type=='generator' and session.get('silhouette_evidence'):
                evidence=session['silhouette_evidence']
                content.append({'type':'text','text':'Retained checkpoint fit to clean RGB masks: '+json.dumps(evidence)})
                for row in sorted(evidence['views'],key=lambda r:r['iou'])[:2]:
                    content.extend([{'type':'text','text':f"Clean view {row['view_id']} silhouette difference; inspect actual RGB before changing geometry."},
                        {'type':'image_url','image_url':{'url':get_image_base64(row['image'])}}])
            return [{'role':'system','content':system},{'role':'user','content':content}]

    class ObjectTools:
        def __init__(self,servers,config):
            self.role=servers;self.tool_servers=[];self.tool_to_server={}
            self.inspections=0
            if self.role=='generator':
                tools=[tool_schema('execute_and_evaluate','Build geometry, render calibrated views, then request verifier feedback.',
                       {'thought':{'type':'string','description':'Brief description of the intended edit.'},
                        'code_diff':{'type':'string','description':'Concise edit summary.'},
                        'code':{'type':'string','description':'Complete runnable new edit relative to the supplied scene and current geometry/appearance contract.'}}),
                       tool_schema('end','Finish only after observing generated renders and verifier feedback.',
                                   {'summary':{'type':'string'},'missing_views':{'type':'string'}})]
                if online_context and not session['grouping_requested']:
                    tools.append(tool_schema('select_edit_domain',
                        'Choose which CURRENT verified error to repair next: geometry or appearance. An appearance choice requires an explicitly reported visible material mismatch and freezes geometry for that edit. All outstanding geometric failures remain failures; this never permits completion or suppresses checks. Useful when repeated small shape edits leave clear mouth/texture defects untouched.',
                        {'domain':{'type':'string','enum':['geometry','appearance']},'reason':{'type':'string'}}))
            else:
                end_fields={name:{'type':'string'} for name in ('visual_difference','edit_suggestion','missing_views')}
                end_fields['visible_part_checks']={'type':'array','minItems':1,
                    'description':'Audit the main body and distinctive visible parts in clean RGB versus the corresponding gray mesh. Include visible convex pads/protrusions, asymmetric limbs, recesses and holes. Put genuinely unseen/occluded parts in missing_views instead.',
                    'items':{'type':'object','additionalProperties':False,
                        'required':['part','view_ids','evidence_status','observed_shape','generated_gray_shape','matches_visible_evidence'],
                        'properties':{'part':{'type':'string'},'view_ids':{'type':'array','items':{'type':'integer'}},
                            'evidence_status':{'type':'string','enum':['visible','unseen','occluded'],'description':'A visible part requires actual supporting view IDs. Unseen or robot-occluded parts prevent completeness but are not visible geometric contradictions.'},
                            'observed_shape':{'type':'string'},'generated_gray_shape':{'type':'string'},'matches_visible_evidence':{'type':'boolean'}}}}
                end_fields.update(visible_geometry_acceptable={'type':'boolean','description':'Does the generated geometry match the already visible clean references, including asymmetric parts? False for a category prototype with wrong body/limb layout. Separate from unseen-surface completeness.'},
                    completion_assessment={'type':'object','additionalProperties':False,
                        'required':['next_action','useful_asset_ready','critical_ambiguity','inferred_regions','reason'],
                        'properties':{'next_action':{'type':'string','enum':['edit','acquire','finish']},
                            'useful_asset_ready':{'type':'boolean','description':'A coherent complete asset can be useful with explicitly inferred hidden details. Not an independent metric quality certificate.'},
                            'critical_ambiguity':{'type':'boolean','description':'True only if unresolved ambiguity materially affects identity, geometry, dimensions or functional features; a small hidden contact patch alone is not critical.'},
                            'inferred_regions':{'type':'array','items':{'type':'string'},'description':'Name inferred regions, using exactly the part names of unseen/occluded checks.'},
                            'reason':{'type':'string'}}},
                    c2_edit_candidates={'type':'array','maxItems':8,
                        'description':'Optional evidence-gated edit proposals for C2. Include only bounded operators that can express a named visible defect; predicted_gain is a relative local estimate, not a success claim. Set operator_supported false when the tool cannot represent the defect.',
                        'items':{'type':'object','additionalProperties':False,'required':['name','predicted_gain','cost','feasible','operator_supported'],
                            'properties':{'name':{'type':'string'},'predicted_gain':{'type':'number','minimum':0},'cost':{'type':'number','exclusiveMinimum':0},
                                'feasible':{'type':'boolean'},'operator_supported':{'type':'boolean'}}}},
                    c2_acquire_candidates={'type':'array','maxItems':16,
                        'description':'Optional C2 view proposals. The physical executor must still replace feasible/overlap with measured endpoint and registration checks before moving; do not treat a proposal as an acquired view.',
                        'items':{'type':'object','additionalProperties':False,'required':['name','expected_gain','cost','overlap','feasible'],
                            'properties':{'name':{'type':'string'},'expected_gain':{'type':'number','minimum':0},'cost':{'type':'number','exclusiveMinimum':0},
                                'overlap':{'type':'number','minimum':0,'maximum':1},'feasible':{'type':'boolean'}}}},
                    complete={'type':'boolean','description':'True only when sufficient evidence supports complete object geometry and appearance.'},
                    next_view={'type':'object','additionalProperties':False,'required':['azimuth_deg','elevation_deg','distance_m','holding_tilt_deg','holding_yaw_deg','reason'],
                        'properties':{'azimuth_deg':{'type':'number'},'elevation_deg':{'type':'number'},'distance_m':{'type':'number'},'holding_tilt_deg':{'type':'number','description':'Absolute left-hand WORLD Y tilt relative to initial grasp, in [-90,75] degrees. Evaluate the view against the CURRENT estimated object rotation; tilt sign alone does not identify the back. Every path requires local IK, collision and visibility checks.'},'holding_yaw_deg':{'type':'number','description':'Absolute WORLD Z holding yaw in [-100,100], applied after Y tilt. Must be 0 if holding_yaw_supported is false.'},'reason':{'type':'string'}}})
                if not online_context:end_fields.pop('next_view',None)
                end_fields['next_edit_domain']={'type':'string','enum':['auto','geometry','appearance'],
                    'description':'Choose appearance for a concrete visible material defect even when unrelated geometry remains wrong; this freezes geometry for only the next edit and keeps all shape failures pending. Auto defaults to geometry first. Never mark shape acceptable merely to permit a material edit.'}
                end_fields['appearance_checks']={'type':'array','minItems':1,
                    'description':'Separate material audit of the body and distinctive markings. Name visible front/side/rear defects, citing actual supplied views; unseen regions are inferred, not visible failures. Use stable part names between attempts.',
                    'items':{'type':'object','additionalProperties':False,
                        'required':['part','view_ids','evidence_status','observed_appearance','generated_appearance','matches_visible_evidence'],
                        'properties':{'part':{'type':'string'},'view_ids':{'type':'array','items':{'type':'integer'}},
                            'evidence_status':{'type':'string','enum':['visible','unseen','occluded']},
                            'observed_appearance':{'type':'string'},'generated_appearance':{'type':'string'},
                            'matches_visible_evidence':{'type':'boolean'}}}}
                tools=[tool_schema('inspect_view','Show an observed RGB and its generated render.',{'view_id':{'type':'integer'}}),
                       tool_schema('end','Return visual evidence and actionable edits to the generator.',
                                   end_fields)]
                if inventory:
                    from policy.observation_inventory import inventory_check_schema
                    end_fields['inventory_checks']=inventory_check_schema(inventory)
                    tools[-1]=tool_schema('end','Audit every observed feature and return current geometric evidence.',end_fields)
                if session['grouping_requested']:
                    from policy.grouping_feedback import grouping_check_schema,feature_membership_schema
                    end_fields['grouping_checks']=grouping_check_schema()
                    if inventory:end_fields['feature_membership_checks']=feature_membership_schema(inventory)
                    tools[-1]=tool_schema('end','Audit component membership separately from frozen surface quality.',end_fields)
                if calibration.get('novel_geometry_audit'):
                    end_fields['candidate_geometry_acceptable']={'type':'boolean','description':'Does the candidate-only overview show a structurally usable exterior, with declared inferred closure actually modeled? This is not accuracy against unseen target surfaces. False for unresolved torn surfaces or large unintended missing faces.'}
                    end_fields['candidate_geometry_checks']={'type':'array','minItems':1,
                        'description':'Explicitly cover ALL SIX overview directions across these findings, including structurally intact regions. Omitted directions require another review of existing renders, not new acquisition.', 'items':{
                        'type':'object','additionalProperties':False,'required':['region','view_tags','issue','requires_repair'],
                        'properties':{'region':{'type':'string'},'view_tags':{'type':'array','minItems':1,'items':{'type':'string','enum':['pos_x','neg_x','pos_y','neg_y','pos_z','neg_z']}},
                            'issue':{'type':'string','description':'Candidate-only structural finding, including correctly modeled regions or justified open thin sheets. Do not claim target agreement from these renders.'},'requires_repair':{'type':'boolean'}}}}
                    tools[-1]=tool_schema('end','Audit acquired evidence and candidate-only structural completeness separately.',end_fields)
            if online_context and self.role=='generator':tools=[t for t in tools if t['function']['name']!='end']
            tools.append(tool_schema('inspect_generated_surface','Measure first-hit positions on the current generated mesh, without reading target geometry. Use object-frame metric query points from the coordinate guides; compare a purported recess/protrusion with adjacent surfaces before requesting a polarity reversal. This does not certify agreement with RGB.',
                {'positions_m':{'type':'array','minItems':1,'maxItems':32,'items':{'type':'array','minItems':3,'maxItems':3,'items':{'type':'number'}}},
                 'toward_observer':{'type':'array','minItems':3,'maxItems':3,'items':{'type':'number'},'description':'Object-frame direction toward the observer; rays travel in its opposite direction.'}}))
            if self.role=='generator':
                if calibration.get('measured_completion_observations'):
                    if not session['grouping_requested']:
                        tools.append(tool_schema('propose_observed_texture',
                            'Prepare a minimal photo-edit program for execute_and_evaluate. Requires an appearance contract. Choose a clear inspected acquired source and a local rectangle for a damaged marking; use an empty patch list only for an intentional global refresh. Validates names and source ROI, but does not edit or approve the asset. UV and materials may change; geometry remains guarded.',
                            {'object_names':{'type':'array','minItems':1,'items':{'type':'string'}},
                             'selection':{'type':'string','enum':['coherent','projected_resolution','global_coherent','depth_coherent','native_photo_patch'],
                                'description':'native_photo_patch directly appends original pixels to unused space in the current single-image atlas for explicit local rectangles. It avoids rebaking other regions but needs fully measured depth/mask support, low projective distortion and free atlas space. It may decline unsupported triangles; inspect the result. depth_coherent requires registered RGB-D for every source and lets closer supported held views compete with pregrasp views through projected resolution/confidence and coherent labels; all depth/visibility vetoes remain. coherent/global_coherent retain the legacy hard clean-source priority; projected_resolution overrides individual supported texels by projected resolution. Global refreshes rebake appearance and need comparison against existing views.'},
                             'seam_leveling':{'type':'boolean','description':'Optional bounded cross-source colour offsets using shared 3D edge samples; only for coherent/global_coherent/depth_coherent with an empty patch list. Keep false for native patches and projected_resolution. It preserves image high-frequency content but cannot correct misaligned markings; independent whole-image regression checks still apply.'},
                             'source_patches':{'type':'array','maxItems':4,'items':{'type':'object','additionalProperties':False,
                                'required':['observation_index','roi_xyxy_1000'],
                                'properties':{'observation_index':{'type':'integer','minimum':0},
                                    'roi_xyxy_1000':{'type':'array','minItems':4,'maxItems':4,'items':{'type':'number','minimum':0,'maximum':1000}}}}}}))
                    tools.append(tool_schema('inspect_acquired_image',
                        'Inspect a native RGB crop and registered depth samples from ANY already acquired record in the catalog. Zero new photos/API inside this tool. Coordinates are normalized 0..1000 on the FULL raw image, not the smaller square review crop. Use [0,0,1000,1000] first if uncertain; then a tight crop. Observation index is distinct from review-view ID.',
                        {'observation_index':{'type':'integer','minimum':0},
                         'roi_xyxy_1000':{'type':'array','minItems':4,'maxItems':4,'items':{'type':'number','minimum':0,'maximum':1000}}}))
                    tools.append(tool_schema('inspect_appearance_pair',
                        'Read-only native-resolution comparison: LEFT acquired RGB, RIGHT CURRENT accepted scene at the identical estimated camera/crop. Use to inspect thin lines, print, texture seams and local edit effects. Uses already acquired records, no new photo or GT. Indices and normalized FULL-raw ROI follow inspect_acquired_image. Requires an accepted scene. Re-request after editing; a stale render is not current evidence.',
                        {'observation_index':{'type':'integer','minimum':0},
                         'roi_xyxy_1000':{'type':'array','minItems':4,'maxItems':4,'items':{'type':'number','minimum':0,'maximum':1000}}}))
                if calibration.get('measurement_mesh',{}).get('sensor_depth_used') and not session['grouping_requested']:
                    tools.append(tool_schema('propose_measured_completion',
                        'For an actual geometry repair on ONE measured RGB-D mesh, propose a bounded closed-surface completion from the CURRENT accepted mesh. Requires a geometry edit contract. Preserves nearby prior appearance; new patches are labeled inferred. Recorded-depth/free-space and topology checks may reject it. No target CAD, no new photos, no model API inside this tool. Stages a candidate only: explicitly adopt_measured_completion() with execute_and_evaluate and inspect afterwards. Do not use on real apertures or multi-part assemblies. One proposal per unchanged checkpoint.',{}))
                    if calibration.get('fresh_measurement_candidate'):
                        tools.append(tool_schema('propose_fresh_measured_completion',
                            'Explicit alternative after acquiring new RGB-D: stage completion from the freshly fused measured candidate, not only the old retained mesh. New photos are otherwise just evidence and do not automatically replace the accepted asset. Single-mesh geometry stage only; preserves nearby prior appearance, checks recorded depth against the accepted asset, and keeps all inference/free-space/topology limits. No automatic adoption or pass: use adopt_measured_completion() and verify if the proposal is ready. May overwrite semantic shape edits, so inspect carefully. Never use for a multipart assembly.',{}))
                tools.append(tool_schema('measure_rgb_landmarks','One measurement batch per edit cycle: choose the most informative visible corners/markings, then execute and verify a model. Triangulate the SAME visible marking in 2..6 supplied calibrated RGB views. Use explicit texture junctions or corners, never view-dependent silhouette points. Coordinates refer to original supplied image pixels. Reports reprojection and conditional uncertainty; does not certify semantic identity or edit a mesh. If at least three spatially distributed landmarks pass, a later fit_visible_part with the exact same target_description uses them as sparse surface constraints.',
                    {'target_description':{'type':'string'},'landmarks':{'type':'array','minItems':1,'maxItems':16,'items':{'type':'object',
                        'properties':{'name':{'type':'string'},'observations':{'type':'array','minItems':2,'maxItems':6,'items':{'type':'object',
                            'properties':{'view_id':{'type':'integer'},'uv':{'type':'array','minItems':2,'maxItems':2,'items':{'type':'number'}}},
                            'required':['view_id','uv'],'additionalProperties':False}}},'required':['name','observations'],'additionalProperties':False}}}))
            if self.role=='generator' and calibration.get('_measurement_io'):
                tools.append(tool_schema('inspect_rgb_planes','Read metric plane hypotheses fitted to acquired RGB stereo points, including projections into the supplied images. No geometry is edited. Only use hypotheses for surfaces independently shown planar in RGB; statistical support extents are not object boundaries.',{}))
            if self.role=='generator' and calibration.get('measured_completion_observations'):
                tools.append(tool_schema('inspect_measured_planes','Fit plane equations to registered RGB-D points near one exact current mesh object. Use for photograph-supported manufactured planes before replacing noisy mesh faces; mesh-vertex PCA can bias dimensions. Returns calibrated projected support, not part boundaries or hidden thickness. No scene change.',{'object_name':{'type':'string'}}))
                tools.append(tool_schema('inspect_measured_cylinder','Fit a smooth lateral-cylinder hypothesis to registered RGB-D points near one exact current mesh object. Use when photographs show a cylindrical shaft but the scan is corrugated; mesh-vertex PCA is only an initialization, not the returned dimensions. Returns measured radius/axis and observed axial support, not hidden endpoints or part membership. No scene change; preserve joints and boundaries in a subsequent bounded edit.',{'object_name':{'type':'string'}}))
                if not session['grouping_requested']:
                    if calibration.get('experimental_local_C2'):
                        tools.append(tool_schema('plan_local_depth_edit',
                            'Experimental C2: declare ONE photographed interior geometry defect and a compact smooth displacement hypothesis. Fit against already registered depth and assess whether its controls are observable. Returns edit_then_verify with executable code, acquire, revise_operation, or retain_then_verify when no consequential displacement is supported; never changes the scene by itself. Use metric samples from acquired images to locate the patch. Cannot fill missing faces, change topology, discover physical parts, or fix texture; rejects patches touching open boundaries. The unchanged numeric and visual checks apply after execution. An insufficiently observed hypothesis can inform later physical view scores.',
                            {'object_name':{'type':'string'},'center_object_m':{'type':'array','minItems':3,'maxItems':3,'items':{'type':'number'}},
                             'radius_m':{'type':'number','minimum':.005,'maximum':.04},
                             'directions_object':{'type':'array','minItems':1,'maxItems':3,'items':{'type':'array','minItems':3,'maxItems':3,'items':{'type':'number'}}},
                             'reason':{'type':'string'}}))
                    tools.append(tool_schema('plan_measured_planar_edit',
                        'After inspecting measured planes, stage bounded denoising of a photographed planar surface on one current group. Choose measured plane IDs, including independently supported thin side planes when available. Projects aligned vertices and locally supported plane intersections within 0.75 mm; locks open boundaries to avoid cracks. Does not guess rectangular dimensions, replace the part, fill holes, or change materials. Requires geometry stage. Execute its returned apply_measured_planar_edit code and review all checks.',
                        {'object_name':{'type':'string'},'plane_ids':{'type':'array','minItems':1,'maxItems':12,'items':{'type':'integer','minimum':0}}}))
            if self.role=='generator' and calibration.get('_measurement_io') and (calibration.get('measurement_mesh') or calibration.get('retained_scene')):
                tools.append(tool_schema('fit_visible_part','Fit ONE visibly smooth convex LOCAL component with ONE ellipsoid to acquired calibrated RGB masks. Multiple lobes or a pad plus a distinct cap need separate requests. In a retained scene this returns parameters and current-surface visibility without changing the mesh. Matching measure_rgb_landmarks evidence additionally constrains the surface; a buried fit may return a mask-supported local edit domain for solid_replace_region. That domain is not measured part geometry. Without a retained scene, integration remains additive and cannot carve a recess or gap. Execute_and_evaluate and inspect gray views afterward; silhouette agreement is not a relief-depth certificate. Do not use for whole-object replacement or unknown hidden parts.',
                    {'target_description':{'type':'string','description':'Unambiguous visible part, material and included subparts; state which surrounding parts to exclude. No coordinates or mesh paths.'}}))
            if self.role=='generator' and calibration.get('retained_scene'):
                tools.append(tool_schema('plan_rgb_patch','Fit a bounded smooth depth warp of an EXISTING named mesh to TWO clean static RGB views, at their native resolution. Select a mostly foreground textured ROI in the supplied reference image pixel coordinates. Keeps reference pixel rays and topology fixed; cannot move that silhouette, open holes, or certify hidden shape. No API call or geometry mutation inside this tool. A held-out-pixel regression rejects the hypothesis. On success explicitly apply_rgb_patch_plan with execute_and_evaluate and inspect all views. Limited to two hypotheses per unchanged mesh.',
                    {'object_name':{'type':'string'},'reference_view_id':{'type':'integer'},'target_view_id':{'type':'integer'},
                     'roi_xyxy':{'type':'array','minItems':4,'maxItems':4,'items':{'type':'number'}},
                     'max_displacement_m':{'type':'number','minimum':.0001,'maximum':.004}}))
                tools.append(tool_schema('plan_surface_part','Prepare a named, boundary-preserving editable surface patch from an EXISTING fit_visible_part result and its semantic masks. No API call and no mesh edit. Explicit topology replacement may remove holes/handles INSIDE the named region; never use on a real opening without evidence. Requires current checkpoint visibility.',
                    {'target_description':{'type':'string'},'object_name':{'type':'string','description':'Exact named mesh from the CURRENT checkpoint. Never use the combined export as a Blender object. Applied identity-world mesh required; existing surface parts use edit_surface_part.'},'radius_m':{'type':'number','minimum':.002,'maximum':.04},'replace_topology':{'type':'boolean'}}))
            self.tool_configs={'object_tools':tools}
            if self.role=='verifier' and verifier_inspections==0:
                # The initial verification message already supplies every
                # observed/color/gray view. Avoid redundant inspection calls;
                # retain all view-coverage and quality acceptance checks.
                self.tool_configs['object_tools']=[t for t in tools if t['function']['name']=='end']

        async def call_tool(self,name,arguments):
            if self.role=='generator' and not session.get('rendering_baseline'):
                session.setdefault('generator_tool_events',[]).append({'name':name})
            if name=='select_edit_domain' and self.role=='generator':
                from policy.geometry_feedback import edit_contract
                if not session['verifications']:return {'text':['No current verification exists, so changing the domain cannot succeed. Use execute_and_evaluate with an unchanged-scene inspection to request a current review; do not repeat select_edit_domain before that review.']}
                feedback=session['verifications'][-1]
                domain=arguments.get('domain');reason=arguments.get('reason','').strip()
                proposed=edit_contract({**feedback,'next_edit_domain':domain})
                if domain not in ('geometry','appearance') or not reason or proposed['stage']!=domain:
                    return {'text':['Requested repair domain is not supported by the current reviewed defects; existing contract retained.']}
                session['selected_edit_domain']={'domain':domain,'reason':reason}
                with (output/'edit_domain_decisions.jsonl').open('a') as stream:
                    stream.write(json.dumps(dict(domain=domain,reason=reason,accepted_execution=session['accepted_execution'],
                        original_geometry_acceptable=feedback.get('visible_geometry_acceptable'),
                        original_appearance_acceptable=feedback.get('visible_appearance_acceptable'),quality_verdict_modified=False))+'\n')
                return {'text':[json.dumps(proposed)]}
            if name=='inspect_acquired_image' and self.role=='generator':
                from policy.acquired_image_tool import inspect_acquired_image
                try:return await asyncio.to_thread(inspect_acquired_image,output,calibration,**arguments)
                except (ValueError,KeyError,OSError) as error:
                    return {'text':['Acquired image inspection rejected: '+str(error)+'. No new photo or asset change.']}
            if name=='inspect_appearance_pair' and self.role=='generator':
                from policy.appearance_pair_tool import inspect_appearance_pair
                try:return await asyncio.to_thread(inspect_appearance_pair,output,calibration,**arguments)
                except (ValueError,KeyError,OSError,subprocess.SubprocessError) as error:
                    return {'text':['Local appearance comparison unavailable: '+str(error)[:500]+'. No asset changed.']}
            if name=='inspect_measured_planes' and self.role=='generator':
                from policy.measured_plane_tool import inspect_measured_planes
                try:return await asyncio.to_thread(inspect_measured_planes,output,calibration,arguments['object_name'])
                except (ValueError,KeyError,OSError) as error:
                    return {'text':['Measured plane inspection unavailable: '+str(error)+'. No geometry changed.']}
            if name=='inspect_measured_cylinder' and self.role=='generator':
                from policy.measured_cylinder_tool import inspect_measured_cylinder
                try:return await asyncio.to_thread(inspect_measured_cylinder,output,calibration,arguments['object_name'])
                except (ValueError,KeyError,OSError,TypeError) as error:
                    return {'text':['Measured cylinder inspection unavailable: '+str(error)+'. No geometry changed.']}
            if name=='propose_observed_texture' and self.role=='generator':
                from policy.observed_texture_plan import propose_observed_texture
                try:return await asyncio.to_thread(propose_observed_texture,output,calibration,current_contract(),**arguments)
                except (ValueError,KeyError,OSError,TypeError) as error:
                    return {'text':['Photo edit plan rejected: '+str(error)+'. No asset changed.']}
            if name=='plan_measured_planar_edit' and self.role=='generator':
                from policy.measured_planar_tool import plan_measured_planar_edit
                try:return await asyncio.to_thread(plan_measured_planar_edit,output,calibration,current_contract(),**arguments)
                except (ValueError,KeyError,OSError,TypeError) as error:
                    return {'text':['Planar edit plan rejected: '+str(error)+'. No geometry changed.']}
            if name=='plan_local_depth_edit' and self.role=='generator':
                from policy.local_edit_tool import plan_local_depth_edit
                try:return await asyncio.to_thread(plan_local_depth_edit,output,calibration,current_contract(),**arguments)
                except (ValueError,KeyError,OSError,TypeError) as error:
                    return {'text':['Local edit hypothesis rejected: '+str(error)+'. No geometry or acceptance changed.']}
            if name in ('propose_measured_completion','propose_fresh_measured_completion') and self.role=='generator':
                from policy.depth_completion_tool import propose_measured_completion
                try:return await asyncio.to_thread(propose_measured_completion,output,calibration,current_contract(),
                    use_fresh_measurement=name=='propose_fresh_measured_completion')
                except (ValueError,OSError,RuntimeError,subprocess.SubprocessError) as error:
                    return {'text':['Completion proposal unavailable: '+str(error)[:500]+'. No accepted asset was changed. Use a local evidence-backed edit or request evidence.']}
            if name=='measure_rgb_landmarks' and self.role=='generator':
                from policy.part_repair_tool import measure_rgb_landmarks
                try:
                    result=await asyncio.to_thread(measure_rgb_landmarks,output,calibration,arguments['target_description'],arguments['landmarks'])
                    # One batch per edit cycle; otherwise a small modelling
                    # budget can be spent on repeated measurements with no
                    # rendered asset. A later cycle can measure another part.
                    self.tool_configs['object_tools']=[t for t in self.tool_configs['object_tools'] if t['function']['name']!='measure_rgb_landmarks']
                    return result
                except (ValueError,KeyError,FileNotFoundError) as error:
                    return {'text':['RGB landmark measurement rejected: '+str(error)+'. No depth evidence or mesh edit was produced.']}
            if name=='plan_rgb_patch' and self.role=='generator' and calibration.get('retained_scene'):
                from policy.part_repair_tool import plan_rgb_patch
                try:return await asyncio.to_thread(plan_rgb_patch,output,calibration,**arguments)
                except (ValueError,KeyError,FileNotFoundError,ImportError) as error:
                    return {'text':['RGB patch planning rejected: '+str(error)+'. No asset changed.']}
            if name=='plan_surface_part' and self.role=='generator' and calibration.get('retained_scene'):
                from policy.part_repair_tool import plan_surface_part
                try:return await asyncio.to_thread(plan_surface_part,output,arguments['target_description'],arguments['radius_m'],arguments['replace_topology'],arguments.get('object_name'))
                except (ValueError,KeyError,FileNotFoundError,ImportError) as error:
                    return {'text':['Surface part plan rejected: '+str(error)+'. No asset changed.']}
            if name=='inspect_generated_surface':
                if self.role=='verifier':
                    self.inspections+=1
                    if self.inspections>=2:
                        self.tool_configs['object_tools']=[t for t in self.tool_configs['object_tools'] if t['function']['name']=='end']
                if not (output/'mesh.ply').is_file():return {'text':['No generated mesh is available yet.']}
                from geometry.mesh_probe import probe_generated_surface
                try:
                    report=await asyncio.to_thread(probe_generated_surface,output/'mesh.ply',arguments['positions_m'],arguments['toward_observer'])
                except (ValueError,ImportError,FileNotFoundError) as error:
                    return {'text':['Generated-mesh probe unavailable ('+type(error).__name__+'). No geometric conclusion.']}
                with (output/'mesh_probes.jsonl').open('a') as stream:stream.write(json.dumps(report)+'\n')
                return {'text':[json.dumps(report)]}
            if name=='inspect_rgb_planes' and self.role=='generator' and calibration.get('_measurement_io'):
                from geometry.rgb_plane_evidence import inspect_planes
                report_path=output/'rgb_plane_hypotheses.json'
                if not report_path.exists():
                    try:
                        report=await asyncio.to_thread(inspect_planes,calibration['_measurement_io']['mvs'],calibration['views'])
                    except (ValueError,FileNotFoundError) as error:
                        return {'text':['RGB plane query unavailable ('+type(error).__name__+'). No geometric evidence or mesh edit was produced. Use the acquired images or request additional views.']}
                    report_path.write_text(json.dumps(report,indent=2))
                return {'text':[report_path.read_text()]}
            if name=='fit_visible_part' and self.role=='generator' and calibration.get('_measurement_io'):
                from policy.part_repair_tool import transactional_part_fit
                return await asyncio.to_thread(transactional_part_fit,output,calibration,arguments['target_description'])
            if name=='execute_and_evaluate' and self.role=='generator':
                from runtime.viga_checkpoint_resume import pending_rendered_answer
                pending_answer=pending_rendered_answer(session,arguments)
                if pending_answer is not None:return pending_answer
                try:validate_scene_code(arguments['code'])
                except (SyntaxError,ValueError) as exc:return {'text':[f'Code rejected: {exc}']}
                if session['grouping_requested'] and any(isinstance(node,ast.Call) and ast.unparse(node.func)=='bpy.ops.mesh.separate' for node in ast.walk(ast.parse(arguments['code']))):
                    return {'text':['Grouping code rejected: bpy.ops.mesh.separate can expand a face selection through stale vertices/edges. Use split_existing_faces(obj, polygon_indices, new_name) and inspect actual memberships. No geometry or component was changed.']}
                if (calibration.get('retained_scene') or calibration.get('scene_edit_mode')=='incremental') and session['accepted_execution'] is not None:
                    # The agent sees the latest accepted renders. Apply its
                    # next local edit to exactly that asset, not an older seed.
                    previous=output/'renders'/str(session['accepted_execution'])/'scene.blend'
                    working=output/'inputs/working_scene.blend';shutil.copy2(previous,working)
                    calibration['retained_scene']={'filename':working.name,
                        'sha256':hashlib.sha256(working.read_bytes()).hexdigest(),
                        'source':'Latest accepted in-cycle asset; incremental edits preserve previous successful changes'}
                    calibration['previous_code_is_context']=True
                    (output/'inputs/cameras.json').write_text(json.dumps(calibration,indent=2))
                # Baseline rendering is an inspection, never an attempted repair.
                contract=({'stage':'inspection','require_geometry_change':False,'preserve_geometry':False}
                          if session.get('rendering_baseline') else current_contract())
                if session['accepted_execution'] is not None:
                    previous_audit=output/'renders'/str(session['accepted_execution'])/'edit_contract.json'
                    if previous_audit.exists():contract['reference_signature']=json.loads(previous_audit.read_text()).get('after_signature')
                calibration['edit_contract']=contract
                (output/'inputs/cameras.json').write_text(json.dumps(calibration,indent=2))
                refresh_path=output/'observed_texture_refresh.json'
                refresh_before=refresh_path.stat().st_mtime_ns if refresh_path.exists() else None
                result=await asyncio.to_thread(executor.execute,arguments['code'])
                # The portable exporter writes a different texture_report.
                # Preserve this execution's measured-photo audit before a
                # possible rollback restores an older accepted asset.
                photo_refresh=(json.loads(refresh_path.read_text())
                    if refresh_path.exists() and refresh_path.stat().st_mtime_ns!=refresh_before else None)
                answer=result['output']
                if not answer.get('image'):restore_accepted_asset()
                audit_path=output/'edit_contract.json'
                if audit_path.exists():
                    audit=json.loads(audit_path.read_text())
                    if not audit.get('accepted',True):
                        session.setdefault('edit_contract_rejections',[]).append(audit)
                        (output/'edit_contract_rejections.json').write_text(json.dumps(session['edit_contract_rejections'],indent=2))
                        return {'text':['Edit rejected before rendering or verifier inference: '+json.dumps(audit)+'\nNext edit contract: '+json.dumps(contract)]}
                if answer.get('image'):
                    import numpy as np
                    from PIL import Image
                    checkpoint=Path(answer['image'][0]).parent
                    for name in ASSET_FILES:
                        if (output/name).exists():shutil.copy2(output/name,checkpoint/name)
                    from policy.verification_evidence import mesh_edit_guard
                    prior_mesh=(output/'renders'/str(session['accepted_execution'])/'mesh.ply'
                        if session['accepted_execution'] is not None else
                        output/'inputs/measurement_mesh.ply' if calibration.get('measurement_mesh') else None)
                    mesh_guard=await asyncio.to_thread(mesh_edit_guard,output/'mesh.ply',prior_mesh)
                    depth_guard=None
                    if (prior_mesh is not None and contract.get('stage')=='geometry'
                            and calibration.get('measurement_mesh',{}).get('sensor_depth_used') is True):
                        from policy.verification_evidence import measured_depth_edit_guard
                        with np.load(output/'measurement_points.npz',allow_pickle=False) as acquired:
                            depth_points=acquired['xyz']
                        depth_guard=await asyncio.to_thread(measured_depth_edit_guard,
                            output/'mesh.ply',prior_mesh,depth_points,anchor=output/'inputs/measurement_mesh.ply')
                        mesh_guard['recorded_depth_regression']=depth_guard
                        mesh_guard['accepted']=mesh_guard['accepted'] and depth_guard['accepted']
                    (checkpoint/'mesh_edit_guard.json').write_text(json.dumps(mesh_guard,indent=2))
                    if not mesh_guard['accepted'] and session['accepted_execution'] is None:
                        return {'text':['Candidate mesh rejected before promotion: '+json.dumps(mesh_guard)+'. Repair the local operation; no accepted asset exists yet.']}
                    session['successful_executions']+=1
                    scores=[];view_fits=[]
                    for view,path in zip(calibration['views'],answer['image']):
                        if view.get('phase')!='pregrasp' or not view.get('mask'):continue
                        observed=np.asarray(Image.open(output/'inputs'/view['mask']))>127
                        rendered=np.asarray(Image.open(Path(path).with_name(Path(path).stem.replace('view_','alpha_')+'.png')))>127
                        scores.append(float((observed&rendered).sum()/max(1,(observed|rendered).sum())))
                        def bounds(mask):
                            y,x=np.where(mask)
                            return [int(x.min()),int(y.min()),int(x.max()),int(y.max())] if len(x) else None
                        view_fits.append({'view_id':view['id'],'iou':scores[-1],
                            'observed_bbox_pixels':bounds(observed),'rendered_bbox_pixels':bounds(rendered)})
                    score=sum(scores)/len(scores) if scores else None
                    accepted=mesh_guard['accepted'] and (score is None or session['accepted_score'] is None or score>=session['accepted_score']-.025)
                    appearance_guard=None
                    if contract.get('stage')=='appearance' and session['accepted_execution'] is not None:
                        from geometry.appearance_regression import appearance_edit_guard
                        appearance_guard=await asyncio.to_thread(appearance_edit_guard,
                            output/'inputs',calibration['views'],session['latest_images'],answer['image'],
                            anchor_images=session.get('appearance_anchor_images'))
                        (checkpoint/'appearance_edit_guard.json').write_text(json.dumps(appearance_guard,indent=2))
                        accepted=accepted and appearance_guard['accepted']
                    rgb_support=None;support_preserved=True
                    if rgb_support_points is not None:
                        import trimesh
                        from geometry.rgb_surface_selection import bidirectional_rgb_support,rgb_support_preserved
                        rgb_support=await asyncio.to_thread(bidirectional_rgb_support,
                            trimesh.load(output/'mesh.ply',force='mesh',process=False),rgb_support_points)
                        if session.get('accepted_RGB_support') is not None:
                            support_preserved=rgb_support_preserved(rgb_support,session['accepted_RGB_support'])
                        accepted=accepted and support_preserved
                    session['checkpoint_history'].append({'execution':executor.count,'clean_reference_iou':score,'accepted':accepted,
                                                          'edit_contract':contract,
                                                          'mesh_edit_guard':mesh_guard,
                                                          'appearance_edit_guard':({k:v for k,v in appearance_guard.items() if k!='views'} if appearance_guard else None),
                                                          'candidate_RGB_support':rgb_support,'RGB_support_preserved':bool(support_preserved),
                                                          'measurement_seed_sha256':calibration.get('measurement_mesh',{}).get('sha256'),
                                                          'retained_scene_sha256':calibration.get('retained_scene',{}).get('sha256'),
                                                          'staged_part_fits':list(calibration.get('_pending_part_fits',[])),
                                                          'selection_uses_gt_mesh':False})
                    (output/'checkpoints.json').write_text(json.dumps(session['checkpoint_history'],indent=2))
                    if accepted:
                        session['latest_images']=answer['image']
                        session['accepted_score']=max(score,session['accepted_score'] or score) if score is not None else None
                        session['accepted_execution']=executor.count
                        session['accepted_RGB_support']=rgb_support
                        session['accepted_pending_part_fits']=list(calibration.get('_pending_part_fits',[]))
                    else:
                        restore_accepted_asset()
                        answer['image']=session['latest_images']
                        answer['text']=[f'Edit rejected (mesh integrity={mesh_guard}, clean IoU={score}, RGB support preserved={support_preserved}, appearance regression={None if appearance_guard is None else appearance_guard["worsened_view_ids"]}); retained previous checkpoint. Preserve observed geometry and supported appearance.']*len(answer['image'])
                    session['accepted_asset_sha256']={name:hashlib.sha256((output/name).read_bytes()).hexdigest()
                        for name in ('mesh.ply','mesh.mtl','texture.png') if (output/name).exists()}
                    session['accepted_asset_sha256'].update({'render/'+Path(path).name:hashlib.sha256(Path(path).read_bytes()).hexdigest()
                        for path in session['latest_images']})
                    from policy.verification_evidence import geometry_signature
                    session['accepted_geometry_signature']=geometry_signature(output/'mesh.ply')
                    from geometry.appearance_regression import ensure_appearance_anchor
                    session['appearance_anchor_images']=await asyncio.to_thread(ensure_appearance_anchor,
                        output/'appearance_anchors',output/'inputs',calibration['views'],session['latest_images'],
                        session['accepted_geometry_signature'],json.loads((output/'render_protocol.json').read_text()),
                        previous_anchor_root=calibration.get('_appearance_anchor_source'))
                    if session['grouping_requested']:
                        from policy.grouping_feedback import partition_signature
                        session['accepted_partition_signature']=partition_signature(output/'editable_geometry.npz')
                    # Upstream zips text with images; an extra trailing text
                    # entry would be silently omitted from model memory.
                    if not answer.get('text'):answer['text']=['']*len(answer['image'])
                    if calibration.get('scene_edit_mode')=='incremental':
                        answer['text'][0]+='\nNext execution loads this accepted Blender scene. Submit only the NEW incremental edit; do not recreate the whole asset or repeat previous transforms. Original material names, shader nodes and UVs are editable.'
                        state=output/'checkpoint_state.json'
                        if state.exists():
                            from policy.visual_context import checkpoint_for_model
                            answer['text'][0]+='\nEditable checkpoint (losslessly grouped): '+json.dumps(checkpoint_for_model(json.loads(state.read_text())),separators=(',',':'))
                    answer['text'][0]+='\nObserved clean-view fit (no GT): '+json.dumps(view_fits)+'. Checkpoint retained='+str(accepted)+'. This regression guard is NOT a quality pass. Correct visible asymmetric geometry before seeking unseen surfaces.'
                    if photo_refresh is not None:
                        answer['text'][0]+='\nPhoto projection attempted in this execution (retained='+str(accepted)+'): '+json.dumps(photo_refresh)+'. Partial face updates do not establish complete patch repair. Inspect unsupported regions and the current native appearance pair before choosing another source or requesting a new photo.'
                    if appearance_guard is not None:
                        concise={k:v for k,v in appearance_guard.items() if k!='views'}
                        concise['views']=[{k:v for k,v in r.items() if k!='blocks'} for r in appearance_guard['views']]
                        answer['text'][0]+='\nSame-pixel acquired-RGB appearance regression: '+json.dumps(concise)
                    if rgb_support is not None:
                        answer['text'][0]+='\nCandidate bidirectional RGB support: '+json.dumps(rgb_support)+'; retained support: '+json.dumps(session.get('accepted_RGB_support'))
                    from geometry.silhouette_evidence import write_evidence
                    evidence=write_evidence(output/'inputs',calibration['views'],session['latest_images'])
                    session['silhouette_evidence']=evidence
                    answer['text'][0]+='\nCurrent retained checkpoint localized clean-mask disagreements: '+json.dumps(evidence)
                    if calibration.get('_rgb_surface_evidence'):
                        from geometry.rgb_surface_residual import inspect_surface
                        try:
                            residual=await asyncio.to_thread(inspect_surface,output/'mesh.ply',calibration['_rgb_surface_evidence'],
                                calibration.get('rgb_plane_hypotheses'),views=calibration['views'])
                            session['rgb_surface_residual']=residual
                            (checkpoint/'rgb_surface_residual.json').write_text(json.dumps(residual,indent=2))
                            answer['text'][0]+='\nCurrent retained mesh against RGB stereo surfaces: '+json.dumps(residual)
                        except (ValueError,FileNotFoundError,ImportError) as error:
                            session['rgb_surface_residual']=None
                            answer['text'][0]+='\nRGB surface residual unavailable ('+type(error).__name__+'); no numerical fit conclusion.'
                    if inventory and calibration.get('inventory_geometry_diagnostics'):
                        from geometry.inventory_geometry import inspect_inventory_geometry
                        report=await asyncio.to_thread(inspect_inventory_geometry,output/'inventory_geometry'/str(executor.count),
                            calibration,inventory,output/'mesh.ply',session['latest_images'])
                        report['retained_execution']=session['accepted_execution']
                        (output/'inventory_geometry'/str(executor.count)/'report.json').write_text(json.dumps(report,indent=2)+'\n')
                        session['inventory_geometry']=report
                    texture_file=output/'texture_report.json'
                    if texture_file.exists():
                        texture=json.loads(texture_file.read_text())
                        support=appearance_support(texture,calibration)
                        answer['text'][0]+='\nCurrent measurement/appearance support: '+json.dumps(support)
                        (output/'observation_support.json').write_text(json.dumps(support,indent=2))
                return answer
            if name=='inspect_view' and self.role=='verifier':
                self.inspections+=1
                # Both online and frozen comparisons have three verifier calls.
                # Reserve the last one for feedback, rather than spending all
                # three on inspect_view and silently returning no verification.
                if self.inspections>=verifier_inspections:
                    self.tool_configs['object_tools']=[t for t in self.tool_configs['object_tools'] if t['function']['name']=='end']
                from policy.geometry_feedback import calibrated_view_index
                requested=arguments['view_id'];views=calibration['views']
                index=calibrated_view_index(views,requested)
                if index is None or not session['latest_images']:return {'text':['No such rendered view']}
                answer={'text':[f'Target view {requested}',f'Generated view {requested}'],
                        'image':[str(output/'inputs'/views[index]['image']),session['latest_images'][index]]}
                geometry=Path(session['latest_images'][index]).parent/'geometry'/Path(session['latest_images'][index]).name
                if geometry.exists():
                    answer['text'].append(f'Generated geometry only, same view {requested}; no texture or GT')
                    answer['image'].append(str(geometry))
                if views[index].get('raw_context'):
                    answer['text'].append(f"Raw RGB context, {views[index].get('phase','held')}: inspect robot occlusion before interpreting mask boundaries or openings")
                    answer['image'].append(str(output/'inputs'/views[index]['raw_context']))
                return answer
            if name=='end':
                if self.role=='verifier':
                    from policy.geometry_feedback import enforce_geometry_feedback
                    arguments=enforce_geometry_feedback(arguments,len(calibration['views']),
                        require_visible_audit=True,require_view_coverage=True,view_ids=[v['id'] for v in calibration['views']])
                    if inventory:
                        from policy.observation_inventory import enforce_inventory_feedback
                        arguments=enforce_inventory_feedback(arguments,inventory,{v['id'] for v in calibration['views']},session.get('inventory_geometry'))
                    if calibration.get('novel_geometry_audit'):
                        from policy.geometry_feedback import enforce_candidate_geometry_feedback
                        arguments=enforce_candidate_geometry_feedback(arguments)
                    if online_context and os.getenv('VIGA_INDEPENDENT_GRAY_REVIEW','0')=='1' and arguments.get('visible_geometry_acceptable') is True:
                        from policy.independent_geometry_review import request_review,apply_veto
                        review=await asyncio.to_thread(request_review,output,calibration,session['latest_images'],model,transport,
                            factory(api_key=key,base_url=endpoint))
                        arguments=apply_veto(arguments,review)
                    from policy.verification_evidence import bind_feedback,observation_signature
                    arguments=bind_feedback(output,session['accepted_geometry_signature'],
                        observation_signature(output,calibration),arguments)
                    from policy.geometry_feedback import modeling_finished
                    arguments['artifact_ready']=modeling_finished(arguments)
                    arguments['completion_scope']='Agent-assessed usable asset, possibly with declared inference; measured completeness and independent quality remain separate.'
                    from policy.geometry_feedback import edit_contract
                    arguments['next_edit_contract']=edit_contract(arguments)
                    from policy.edit_diagnostics import operation_diagnostics
                    arguments['operation_diagnostics']=operation_diagnostics(output)
                    if session['grouping_requested']:
                        from policy.grouping_feedback import enforce_grouping_feedback
                        from policy.geometry_feedback import grouping_contract
                        state=json.loads((output/'checkpoint_state.json').read_text())
                        arguments=enforce_grouping_feedback(arguments,[o['name'] for o in state['objects']],
                            [v['id'] for v in calibration['views']],inventory=inventory)
                        arguments['next_edit_contract']=grouping_contract()
                        arguments['grouping_evidence_binding']={'partition_signature':session['accepted_partition_signature'],
                            'observation_signature':current_observations}
                    session['verifications'].append(arguments)
                    session.pop('selected_edit_domain',None)
                    (output/'verifications.json').write_text(json.dumps(session['verifications'],indent=2))
                elif not session['successful_executions'] or not session['verifications']:
                    return {'text':['Generate and verify a mesh before ending.']}
                else:
                    session['ended']=True
                    (output/'agent_summary.json').write_text(json.dumps(arguments,indent=2))
                return {'text':[json.dumps(arguments)]}
            raise ValueError('Unregistered tool')

        async def cleanup(self):pass

    generator_module.PromptBuilder=verifier_module.PromptBuilder=ObjectPromptBuilder
    generator_module.ExternalToolClient=verifier_module.ExternalToolClient=ObjectTools
    if online_context and seed_code:
        # Re-render the last accepted geometry using the CURRENT observations.
        # This is an observation-only baseline, not a new model call or GT fit.
        # It makes the existing silhouette rollback gate span online cycles.
        # Mesh-edit programs are not idempotent. Their already accepted mesh is
        # preloaded; executing the old edit again would double offsets/booleans.
        baseline_code='import bpy\n# Retain the preloaded accepted mesh.\n' if calibration.get('previous_code_is_context') else seed_code
        session['rendering_baseline']=True
        try:baseline=await ObjectTools('generator',{}).call_tool('execute_and_evaluate',{'code':baseline_code})
        finally:session['rendering_baseline']=False
        if not baseline.get('image'):
            raise RuntimeError('Previous online checkpoint could not be re-rendered')
        session['checkpoint_history'][0]['source']='previous_online_checkpoint_rerender'
        (output/'checkpoints.json').write_text(json.dumps(session['checkpoint_history'],indent=2))
    config={'model':model,'api_key':key,'api_base_url':endpoint,'output_dir':str(output),
            'generator_tools':'generator','verifier_tools':'verifier','max_rounds':rounds,
            'memory_length':200,'num_candidates':1,'clear_memory':True,'no_tools':False}
    class FeedbackVerifier(verifier_module.VerifierAgent):
        async def run(self,user_message):
            # Each newly generated mesh gets its own inspection allowance.
            self.tool_client=ObjectTools('verifier',{})
            return await super().run(user_message)
    verifier=FeedbackVerifier({**config,'max_rounds':verifier_inspections+1})
    generator=generator_module.GeneratorAgent(config,verifier)
    if resume_memory is not None:
        generator.memory=copy.deepcopy(resume_memory)
        generator.tool_client.tool_configs['object_tools']=[t for t in generator.tool_client.tool_configs['object_tools'] if t['function']['name']!='measure_rgb_landmarks']
    # Online acquisition decisions run between bounded upstream calls while
    # retaining the same generator memory. Offline comparisons stay unchanged.
    session['generation_attempts']=[]
    try:
        if online_context and seed_code and replay_code is None:
            from policy.online_generation import review_initial_checkpoint
            await review_initial_checkpoint(verifier,generator,session,baseline,output)
        if replay_code is not None:
            arguments={'code':replay_code,'thought':'Recover the saved complete initial construction after a local adapter failure. No new generation request.','code_diff':'Replay retained initial construction.'}
            answer=await generator.tool_client.call_tool('execute_and_evaluate',arguments)
            if not answer.get('image'):raise RuntimeError('Saved construction could not render')
            await verifier.run({'argument':arguments,'execution':answer,'init_plan':None})
            session['generation_attempts']=[{'attempt':1,'saved_code_replayed':True,'new_rendered_executions':session['successful_executions'],
                'new_verifications':len(session['verifications']),'verified':bool(session['verifications']),'model_calls_total':transport.calls}]
            (output/'generation_attempts.json').write_text(json.dumps(session['generation_attempts'],indent=2))
        elif online_context or rounds == 1:
            from policy.online_generation import run_online_generation
            await run_online_generation(generator,session,transport,output,rounds,
                acquisition_available=bool(online_context) and online_context.get('mode')!='frozen_model_cycle_replay')
        else:
            before=session['successful_executions']
            await generator.run()
            session['generation_attempts'].append({
                'attempt':1,'new_rendered_executions':session['successful_executions']-before,
                'verified':bool(session['verifications']),
                'model_calls_total':transport.calls})
            (output/'generation_attempts.json').write_text(json.dumps(session['generation_attempts'],indent=2))
    finally:
        await generator.cleanup();await verifier.cleanup()
    if not session['successful_executions'] or not session['verifications']:
        raise RuntimeError('VIGA did not produce a rendered and verified mesh')
    return {**session,'api_calls':transport.calls,'upstream_commit':PINNED_COMMIT,
            'framework':'VIGA GeneratorAgent + VerifierAgent + Executor; local calibrated I/O adapters'}
