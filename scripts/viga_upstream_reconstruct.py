"""Pinned upstream VIGA policy with saved-account transport and task-only input.

Preserves original prompts, tool functions, renderers, memory and decision loops.
It is a multiview task adaptation, not reproduction of the paper's dataset/model.
"""
from _bootstrap import ROOT
import argparse,ast,asyncio,copy,hashlib,importlib.util,json,os,shlex,shutil,subprocess,sys,time,types
from pathlib import Path
from project_paths import WORKSPACE
from harness.authentication import authentication_mode,harness_config
from policy.viga_adapter import load_upstream,PINNED_COMMIT
from policy.account_tool_transport import CodexToolTransport

# The executed project is snapshotted into .runtime; the pinned external
# checkout remains an installed dependency under the original workspace.
UPSTREAM=WORKSPACE/'code/upstream/VIGA'
BLENDER=WORKSPACE/'omnisugar/software/blender-4.5.3-linux-x64/blender'


def load_file(name,path):
    spec=importlib.util.spec_from_file_location(name,path);module=importlib.util.module_from_spec(spec)
    sys.modules[name]=module;spec.loader.exec_module(module);return module


def guard_scene(code):
    # Execution boundary only: no geometric acceptance checks or custom tools.
    for node in ast.walk(ast.parse(code)):
        if isinstance(node,(ast.Import,ast.ImportFrom)):
            names=[a.name.split('.')[0] for a in node.names] if isinstance(node,ast.Import) else [str(node.module).split('.')[0]]
            if any(n not in {'bpy','bmesh','math','mathutils','random','numpy'} for n in names):raise ValueError('Scene-only Python imports required')
        if isinstance(node,ast.Name) and node.id in {'open','eval','exec','compile','__import__','globals','locals'}:raise ValueError('External file or process execution is outside this task')
        if isinstance(node,ast.Attribute) and node.attr in {'libraries','filepath','save_as_mainfile','open_mainfile'}:raise ValueError('Native wrapper owns file access')


def initial_code(camera):
    k=camera['intrinsics'];w,h=camera['width'],camera['height'];fx,fy,cx,cy=k
    return ("import bpy\nfrom mathutils import Matrix,Vector\n"
        "bpy.ops.object.select_all(action='SELECT')\nbpy.ops.object.delete(use_global=False)\n"
        "scene=bpy.context.scene\nscene.world.color=(0.7,0.7,0.7)\n"
        "bpy.ops.object.camera_add()\ncamera=bpy.context.object\ncamera.name='Camera1'\n"
        "camera.data.type='PERSP'\ncamera.data.sensor_fit='HORIZONTAL'\ncamera.data.sensor_width=36\n"
        f"camera.data.lens={fx*36/w!r}\ncamera.data.shift_x={(w/2-(cx+.5))/w!r}\ncamera.data.shift_y={(cy+.5-h/2)*(fx/fy)/w!r}\n"
        "camera.data.clip_start=.005\ncamera.data.clip_end=10\n"
        f"camera.matrix_world=(Matrix({camera['camera_rotation_ros_to_object']!r})@Matrix.Diagonal((1,-1,-1))).to_4x4()\ncamera.location=Vector({camera['camera_position_object']!r})\n"
        "scene.camera=camera\n"
        "bpy.ops.object.light_add(type='AREA',location=camera.location)\nlight=bpy.context.object\nlight.data.energy=15\nlight.data.shape='DISK'\nlight.data.size=.5\nlight.rotation_euler=camera.rotation_euler\n")


async def execute(args):
    if authentication_mode()!='chatgpt':raise ValueError('This controlled baseline uses the saved account only')
    cfg=harness_config('chatgpt','reconstruction');out=args.output.resolve();out.mkdir(parents=True,exist_ok=False)
    source=args.source.resolve();calibration=json.loads((source/'inputs/cameras.json').read_text())
    protocol=calibration['input_protocol']
    if protocol.get('known_camera_extrinsics_supplied') is not False or not protocol.get('estimated_relative_poses') or protocol.get('GT_mesh_input') is not False:raise ValueError('Expected unknown-extrinsic observation-only source')
    native_files=['agents/generator.py','agents/verifier.py','agents/prompt_builder.py','tools/blender/exec.py',
        'tools/initialize_plan.py','tools/generator_base.py','tools/verifier_base.py','tools/blender/investigator.py',
        'tools/blender/investigator_core.py','data/blenderbench/generator_script.py','data/blenderbench/verifier_script.py',
        'prompts/blenderbench/generator.py','prompts/blenderbench/verifier.py']
    commit=subprocess.check_output(['git','-C',str(UPSTREAM),'rev-parse','HEAD'],text=True).strip()
    if commit!=PINNED_COMMIT:raise ValueError('Changed upstream revision')
    hashes={}
    for name in native_files:
        content=(UPSTREAM/name).read_bytes();pinned=subprocess.check_output(['git','-C',str(UPSTREAM),'show',commit+':'+name])
        if content!=pinned:raise ValueError('Native source modified: '+name)
        hashes[name]=hashlib.sha256(content).hexdigest()
    target=out/'inputs';target.mkdir()
    for v in calibration['views']:shutil.copy2(source/'inputs'/v['image'],target/v['image'])
    (out/'cameras.json').write_text(json.dumps(calibration,indent=2))
    init=out/'initial.py';init.write_text(initial_code(calibration['views'][0]))
    # Machine-local executable wrapper: preserve original renderer and arguments.
    shim=out/'blender.sh';shim.write_text('#!/bin/sh\nexport LD_LIBRARY_PATH='+shlex.quote(str(WORKSPACE/'omnisugar/envs/isaac/lib'))+'\nexec '+shlex.quote(str(BLENDER))+' "$@"\n');shim.chmod(0o755)
    env=os.environ.copy();env['LD_LIBRARY_PATH']=str(WORKSPACE/'omnisugar/envs/isaac/lib')
    with (out/'initial.log').open('w') as log:
        result=subprocess.run([str(BLENDER),'--background','--factory-startup','--python',str(init),
            '--python-expr',f"import bpy; bpy.ops.wm.save_as_mainfile(filepath={str(out/'scene.blend')!r})"],env=env,stdout=log,stderr=subprocess.STDOUT)
    if result.returncode:raise RuntimeError('Empty scene bootstrap failed')
    generator_module,verifier_module,executor_module=load_upstream()
    sys.path.insert(0,str(UPSTREAM/'tools/blender'))
    modules={key:load_file('native_viga_'+key,UPSTREAM/path) for key,path in dict(
        plan='tools/initialize_plan.py',generator_end='tools/generator_base.py',verifier_end='tools/verifier_base.py',
        investigator='tools/blender/investigator.py').items()}
    modules['executor']=executor_module
    transport=CodexToolTransport(out,reasoning_effort=cfg.reasoning_effort,compact_images=False,
        replay_prefix=args.replay_prefix)
    generator_module.get_model_response=lambda c,a,n:transport.call('generator',c,a,n)
    verifier_module.get_model_response=lambda c,a,n:transport.call('verifier',c,a,n)
    generator_module.OpenAI=verifier_module.OpenAI=lambda **kw:types.SimpleNamespace(authentication='chatgpt')
    config=dict(mode='blenderstudio',model=cfg.model,api_key='',api_base_url=None,
        max_rounds=args.max_rounds,memory_length=12,clear_memory=True,explicit_comp=False,no_tools=False,
        prompt_setting='none',num_candidates=1,init_code_path=str(init),init_image_path=None,
        target_image_path=str(target),output_dir=str(out),resource_dir=None,task_name=None,
        generator_tools='generator',verifier_tools='verifier',
        blender_command=str(shim),blender_file=str(out/'scene.blend'),blender_save=str(out/'scene.blend'),
        blender_script=str(UPSTREAM/'data/blenderbench/generator_script.py'),gpu_devices=args.gpu,
        target_description=(source/'brief.txt').read_text()+
            '\nThe initial scene contains only a camera/light. Construct the observed object geometry in metres from empty geometry. '
            'Camera1 starts at observation 0; other attached photographs show the same object from other estimated cameras. '
            'The renderer owns saving/rendering. No external files or imported object assets. All visible object parts should be named and independently editable. '
            'Estimated measurement information, not true calibration or reference object: '+json.dumps(calibration))
    events=[]
    class NativeTools:
        def __init__(self,role,config):
            self.role=role;self.config=config;self.tool_servers=[role];self.tool_configs={};self.tool_to_server={};self.routes={}
        async def connect_servers(self):
            keys=['executor','generator_end','plan'] if self.role=='generator' else ['verifier_end','investigator']
            for key in keys:
                module=modules[key];response=module.initialize(self.config)
                if response['status']!='success':raise ValueError(response)
                schemas=copy.deepcopy(response['output']['tool_configs'])
                for t in schemas:
                    t['function'].setdefault('parameters',dict(type='object',properties={},additionalProperties=False))
                self.tool_configs[key]=schemas
                for name in dir(module):
                    function=getattr(module,name)
                    if callable(function) and getattr(function,'__module__',None)==module.__name__:
                        self.routes[name]=function;self.tool_to_server[name]=key
        async def call_tool(self,name,arguments):
            start=time.monotonic()
            try:
                if name=='execute_and_evaluate':guard_scene(arguments.get('code',''))
                value=self.routes[name](**arguments)
            except (ValueError,TypeError) as exc:
                value=dict(status='error',output=dict(text=[f'{type(exc).__name__}: {exc}']))
            transport.restore_replayed_tool_evidence(self.role,name,arguments,value['output'])
            events.append(dict(role=self.role,tool=name,status=value.get('status'),elapsed_s=time.monotonic()-start))
            (out/'native_tool_events.json').write_text(json.dumps(events,indent=2))
            return value['output']
        async def cleanup(self):pass
    generator_module.ExternalToolClient=verifier_module.ExternalToolClient=NativeTools
    # PromptBuilder/run/update-memory are not replaced.
    verifier=verifier_module.VerifierAgent(config);await verifier.tool_client.connect_servers()
    generator=generator_module.GeneratorAgent(config,verifier);await generator.tool_client.connect_servers()
    for role,agent in [('generator',generator),('verifier',verifier)]:
        (out/(role+'_system_prompt.json')).write_text(json.dumps(agent.system_prompt,indent=2))
    meta=dict(framework='VIGA upstream policy',upstream_commit=commit,upstream_sha256=hashes,
        model=cfg.model,reasoning_effort=cfg.reasoning_effort,authentication='chatgpt',known_extrinsics_given=False,GT_given=False,
        supplied_mesh=False,dense_depth_given=False,view_count=len(calibration['views']),max_generator_rounds=args.max_rounds,
        max_verifier_rounds=args.max_rounds,num_candidates=1,original_prompts=True,original_loop_and_memory=True,
        original_tool_functions=True,original_generator_and_verifier_renderer=True,extra_gray_review=False,extra_geometry_gates=False,
        additional_image_history_compaction=False,task_adaptations=['12 sensor photographs instead of official benchmark inputs',
            'Estimated scale/pose brief and camera-only initial scene','Current account model via recorded JSON tool transport',
            'Native tool functions called in-process instead of MCP stdio','Empty end-tool schema made explicit','Scene-only execution guard'],
        scope='Official BlenderBench policy and tools adapted to this multiview task; not native paper dataset/model reproduction',
        software_sha256={str(Path(__file__).name):hashlib.sha256(Path(__file__).read_bytes()).hexdigest()},
        source=str(source),episode_status='running',smoke_test=args.smoke)
    if args.replay_prefix:
        meta['exact_prefix_replay']=str(args.replay_prefix.resolve())
        meta['replay_scope']='Same requests and image bytes checked; previous decisions reused without a model request. Original round budget includes the replayed steps.'
        meta['replay_tool_evidence']='Identical past tool decisions restore their saved renders and scene checkpoint; raw photographs remain byte-checked.'
    (out/'metadata.json').write_text(json.dumps(meta,indent=2));started=time.monotonic()
    try:
        if args.smoke:
            center=[sum(x)/2 for x in zip(*calibration['observed_initial_envelope']['estimated_bounds_object_m'])]
            code=init.read_text()+f'\nbpy.ops.mesh.primitive_cube_add(size=.04,location={center!r})\nbpy.context.object.name="SmokeBody"\n'
            answer=await generator.tool_client.call_tool('execute_and_evaluate',dict(code=code,thought='Infrastructure check',code_diff='Add synthetic cube'))
            if not answer.get('image'):raise ValueError('Native renderer returned no image: '+str(answer))
            await verifier.tool_client.call_tool('reload_scene',{})
            answer=await verifier.tool_client.call_tool('investigate',dict(operation='focus',object_name='SmokeBody'))
            if not answer.get('image'):raise ValueError('Native investigator returned no image: '+str(answer))
        else:await generator.run()
        with (out/'export.log').open('w') as log:
            exported=subprocess.run([str(BLENDER),'--background',str(out/'scene.blend'),'--python-exit-code','2',
                '--python',str(ROOT/'scripts/blender_export_native.py'),'--',str(out)],env=env,stdout=log,stderr=subprocess.STDOUT)
        if exported.returncode:raise RuntimeError('Native geometry export failed')
        meta['episode_status']='completed'
    except Exception as exc:
        meta.update(episode_status='failed',error=f'{type(exc).__name__}: {exc}');raise
    finally:
        meta.update(model_calls=transport.calls,elapsed_s=time.monotonic()-started)
        (out/'metadata.json').write_text(json.dumps(meta,indent=2))
        await generator.cleanup();await verifier.cleanup()
    print(json.dumps(meta))


def main():
    p=argparse.ArgumentParser();p.add_argument('--source',type=Path,required=True);p.add_argument('--output',type=Path,required=True)
    p.add_argument('--max-rounds',type=int,default=10);p.add_argument('--gpu',default='2');p.add_argument('--smoke',action='store_true')
    p.add_argument('--replay-prefix',type=Path,help='Recorded account_calls prefix; exact context and image identity required before replay')
    asyncio.run(execute(p.parse_args()))


if __name__=='__main__':main()
