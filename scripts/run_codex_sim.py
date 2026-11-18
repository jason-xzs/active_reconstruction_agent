"""Launch the fixed dual-camera Codex harness with a frozen source manifest."""
from _bootstrap import ROOT
import argparse,hashlib,json,os,shutil,subprocess,time
from pathlib import Path
from runtime.request_budget import ledger
from project_paths import WORKSPACE


def validate_runtime_workspace(workspace):
    """Reject a relocated source's wrong dependency root before paid requests."""
    base=Path(workspace)/'omnisugar/envs/isaac'
    urdf=Path(os.getenv('FRANKA_URDF',str(base/'lib/python3.11/site-packages/isaacsim/exts/isaacsim.robot_motion.motion_generation/motion_policy_configs/franka/lula_franka_gen.urdf')))
    missing=[str(p) for p in (base/'bin/python',urdf) if not p.is_file()]
    if missing:
        raise ValueError('Installed robot dependencies are missing. Set RECONSTRUCTION_WORKSPACE to the shared installation workspace when executing archived source: '+', '.join(missing))


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--output',type=Path,required=True);p.add_argument('--object',choices=('cube','doll','teddy'),default='teddy')
    p.add_argument('--asset',type=Path);p.add_argument('--model',default='gpt-6-sol')
    p.add_argument('--auth',choices=('chatgpt','api-key'),default=os.getenv('HARNESS_AUTH_MODE','chatgpt'),
                   help='Use saved Codex ChatGPT login by default; API is an explicit historical option')
    p.add_argument('--api-key-file',type=Path,default=ROOT/'apikey.txt',
                   help='Harness API credential, independent of the interactive Codex account login')
    p.add_argument('--policy',choices=('codex-harness','code-as-policies'),default='codex-harness')
    p.add_argument('--grasp-policy-input',choices=('uncalibrated','rgb-proprio','legacy-geometry'),default='uncalibrated',
                   help='Unknown extrinsics with agent-selected depth queries; rgb-proprio omits depth. Legacy geometry is historical reproduction only.')
    p.add_argument('--view-policy',choices=('agent','uniform','angular_nbv','rotation_diversity'),default='agent')
    p.add_argument('--acquisition-space',choices=('free','rotation-grid'),default='free')
    p.add_argument('--acquisition-fixture',type=Path,help='Explicit matched post-grasp acquisition-only ablation; never a full-grasp fallback')
    p.add_argument('--task',choices=('full','grasp'),default='full')
    p.add_argument('--width',type=int,default=640);p.add_argument('--height',type=int,default=480)
    p.add_argument('--initial-offset-xy',type=float,nargs=2,default=(0.,0.))
    p.add_argument('--initial-yaw-deg',type=float,default=0.)
    p.add_argument('--antialiasing',choices=('Off','FXAA','TAA','DLAA','DLSS'),default='DLSS')
    p.add_argument('--views',type=int,default=6);p.add_argument('--max-steps',type=int,default=36000)
    p.add_argument('--max-requests',type=int,default=0,help='Optional development threshold; 0 disables it')
    p.add_argument('--max-tokens',type=int,default=0,help='Optional reported-token threshold; 0 disables it')
    p.add_argument('--max-agent-turns',type=int,default=64)
    p.add_argument('--max-asset-versions',type=int,default=6)
    p.add_argument('--memory-mode',choices=('off','learn','frozen'),default='learn')
    p.add_argument('--session-strategy',choices=('fresh','resume-purpose'),default='resume-purpose',help='Continue each camera-purpose conversation; fresh reproduces the historical control')
    p.add_argument('--experience-library',type=Path,default=ROOT/'outputs/_control/experience_library')
    p.add_argument('--max-grasp-attempts',type=int,default=3,
                   help='Agent retries with fresh images and failed-attempt feedback; no fixed-grasp fallback')
    p.add_argument('--render-device',default='cuda:0')
    p.add_argument('--perception-device',default='cuda:2')
    a=p.parse_args()
    from harness.workflows import preflight as workflow_preflight
    workflow_release=workflow_preflight()
    os.environ['HARNESS_AUTH_MODE']=a.auth
    if a.auth=='api-key':
        from runtime.credentials import astra_key
        os.environ['AGENT_API_KEY_FILE']=str(a.api_key_file.resolve())
        if not astra_key(required=False):p.error('No API key found in --api-key-file or GPT6_ASTRA_API_KEY')
    else:
        if a.policy!='codex-harness':p.error('Current CaP transport requires API authentication; it has not been validated with saved account login')
        from harness.authentication import cli_environment
        login=subprocess.run([shutil.which('codex') or 'codex','login','status'],capture_output=True,text=True,
                             env=cli_environment('chatgpt'),timeout=30)
        if login.returncode or 'ChatGPT' not in login.stdout+login.stderr:p.error('Saved Codex ChatGPT login is unavailable; authenticate the existing CLI account')
    from runtime.sensor_contract import validate_sensor_contract
    try:validate_sensor_contract(a.policy,a.grasp_policy_input,a.task,a.view_policy,a.acquisition_space)
    except ValueError as exc:p.error(str(exc))
    try:validate_runtime_workspace(WORKSPACE)
    except ValueError as exc:p.error(str(exc))
    if a.asset is not None and not a.asset.is_file():p.error('--asset must name an existing asset.json')
    if a.acquisition_fixture and (not a.acquisition_fixture.is_file() or a.acquisition_space!='rotation-grid' or a.task!='full' or a.grasp_policy_input!='uncalibrated' or a.object!='cube' or a.asset or a.policy!='codex-harness'):
        p.error('Acquisition fixture requires existing fixture, cube, full, uncalibrated Codex and rotation-grid')
    if not 1<=a.max_grasp_attempts<=3:p.error('Choose 1..3 bounded grasp attempts')
    if not a.render_device.startswith('cuda:') or not a.render_device[5:].isdigit():p.error('Render device must be cuda:<index>')
    # Isaac's Vulkan renderer uses physical GPU indices. Hiding GPUs through
    # CUDA_VISIBLE_DEVICES can make its camera annotators unavailable.
    if os.getenv('CUDA_VISIBLE_DEVICES'):p.error('Use --render-device and --perception-device without CUDA_VISIBLE_DEVICES for Isaac')
    out=a.output.resolve();out.mkdir(parents=True,exist_ok=False)
    if a.model not in ('gpt-6-sol','gpt-5.6-sol'):p.error('This bounded pilot uses the user-authorized Sol models')
    if a.auth=='api-key':
        with ledger(out) as state:
            state.setdefault('model_policies',{}).setdefault(a.model,{
                'attempts':None,'reported_tokens':None,'output_tokens':None,'text_chars':240000,'unknown_responses':None})
    cmd=['/share/personal/xiangzishang/omnisugar/envs/isaac/bin/python',str(ROOT/'src/simulation.py'),
        '--headless','--enable_cameras','--task',a.task,'--robot-policy',a.policy,
        '--grasp-policy-input',a.grasp_policy_input,
        '--sensor-mode','rgb' if a.grasp_policy_input=='rgb-proprio' and a.policy=='codex-harness' else 'rgbd',
        '--view-policy',a.view_policy,
        '--acquisition-space',a.acquisition_space,
        '--camera-width',str(a.width),'--camera-height',str(a.height),'--antialiasing',a.antialiasing,
        '--initial-offset-xy',*[str(v) for v in a.initial_offset_xy],'--initial-yaw-deg',str(a.initial_yaw_deg),
        '--reconstruction-mode','capture',
        '--grasp-cameras','top','wrist_left','--reconstruction-cameras','top','wrist_right',
        '--max-grasp-attempts',str(a.max_grasp_attempts),'--explore-views',str(a.views),'--view-hold-steps','24',
        '--max-view-steps','1200','--max-steps',str(a.max_steps),'--output-dir',str(out),
        '--device',a.render_device,f'--kit_args=--/renderer/activeGpu={int(a.render_device[5:])} --/renderer/multiGpu/enabled=false']
    cmd+=['--asset',str(a.asset.resolve())] if a.asset else ['--object',a.object]
    if a.acquisition_fixture:cmd+=['--acquisition-fixture',str(a.acquisition_fixture.resolve())]
    env=dict(os.environ);env.update(AGENT_MODEL=a.model,AGENT_ACTION_MODEL=a.model,
        HARNESS_AUTH_MODE=a.auth,
        AGENT_PERCEPTION_MODEL=a.model,AGENT_REASONING_EFFORT='medium',
        GPT6_ASTRA_BASE_URL=os.getenv('GPT6_ASTRA_BASE_URL','https://ai2robcowork.site/openai/v1'),
        SAM_TEMPORAL_MASKS='1',SAM_TARGET_CROP='1',PYTHONPATH=str(ROOT/'src'),
        AGENT_SERVICE_RETRY_ATTEMPTS='2',HARNESS_MAX_REQUESTS=str(a.max_requests),
        AGENT_EPISODE_ROOT=str(out),
        HARNESS_MAX_TOKENS=str(a.max_tokens),HARNESS_MAX_TURNS=str(a.max_agent_turns),
        HARNESS_MAX_ASSET_VERSIONS=str(a.max_asset_versions),PERCEPTION_DEVICE=a.perception_device,
        RECONSTRUCTION_WORKSPACE=str(WORKSPACE),AGENT_BUDGET_FILE=str(ROOT/'outputs/_control/api_budget.json'))
    if a.auth=='chatgpt':
        env={k:v for k,v in env.items() if not k.startswith('GPT6_ASTRA') and k not in ('AGENT_API_KEY_FILE','OPENAI_API_KEY','CODEX_API_KEY','OPENAI_BASE_URL')}
    from preflight_runner import snapshot_source,retire_execution_copy
    previous=os.environ.copy()
    try:
        os.environ.clear();os.environ.update(env)
        frozen,cmd=snapshot_source(out,cmd)
    finally:
        os.environ.clear();os.environ.update(previous)
    env['PYTHONPATH']=str(frozen/'src')
    env['HARNESS_EXPERIENCE_LIBRARY']='' if a.memory_mode=='off' else str(a.experience_library.resolve())
    env['HARNESS_SESSION_STRATEGY']=a.session_strategy
    manifest=json.loads((out/'source_manifest.json').read_text())
    from harness.authentication import authentication_manifest
    manifest.update({'model':a.model,'reasoning_effort':'medium','policy':a.policy,'view_policy':a.view_policy,'acquisition_space':a.acquisition_space,
        'harness_workflow_release':workflow_release,
        'session_strategy':a.session_strategy,
        'authentication':authentication_manifest(a.auth,a.api_key_file.resolve(),env),
        'grasp_policy_input':a.grasp_policy_input,
        'memory_mode':a.memory_mode,'experience_library':str(a.experience_library.resolve()) if a.memory_mode!='off' else None,
        'sensor':{'width':a.width,'height':a.height,'antialiasing':a.antialiasing},
        'initial_condition':{'offset_xy_m':a.initial_offset_xy,'yaw_deg':a.initial_yaw_deg},
        'iteration_limits':{'held_views':a.views,'max_agent_turns':a.max_agent_turns,'max_asset_versions':a.max_asset_versions,
                            'max_grasp_attempts':a.max_grasp_attempts,
                            'max_requests':a.max_requests or None,'reported_token_threshold':a.max_tokens or None},
        'devices':{'render':a.render_device,'perception':a.perception_device},
        'camera_contract':{'grasp':['top','wrist_left'],'reconstruction':['top','wrist_right']},
        'experimental_history_overlap':os.getenv('MEASURED_HISTORY_OVERLAP','0')=='1',
        'purpose':'bounded development validation; not a formal success-rate claim'})
    (out/'source_manifest.json').write_text(json.dumps(manifest,indent=2))
    if a.acquisition_fixture:
        import hashlib
        manifest.update(artifact_role='acquisition_only_continuation',initialization_fixture_sha256=hashlib.sha256(a.acquisition_fixture.read_bytes()).hexdigest(),
            initialization_scope='Same simulator initial state derived from a previously executed Codex grasp; zero velocities and frozen real seed captures. No new grasp claimed.')
        (out/'source_manifest.json').write_text(json.dumps(manifest,indent=2))
    (out/'status.json').write_text(json.dumps({'state':'running'}))
    started=time.monotonic()
    from runtime.recorded_process import run_recorded
    with (out/'run.log').open('w') as log:result,interruption_signal=run_recorded(cmd,out,log,env,ROOT)
    audit_returncode=None
    if a.grasp_policy_input!='legacy-geometry' and (out/'actions.json').exists() and (out/'metadata.json').exists():
        command=[str(WORKSPACE/'omnisugar/envs/viga/bin/python'),str(frozen/'scripts/audit_unknown_episode.py'),'--episode',str(out)]
        if a.memory_mode=='learn':command+=['--publish-library',str(a.experience_library.resolve())]
        with (out/'evaluation/audit.log').open('w') as log:
            try:audit_returncode=subprocess.run(command,stdout=log,stderr=log,env=env,cwd=ROOT,timeout=60).returncode
            except subprocess.TimeoutExpired:audit_returncode=124
    # Kit may terminate with zero even after its exception path. Artifact state
    # is authoritative, while the raw exit code is retained for diagnosis.
    effective=128+interruption_signal if interruption_signal else result.returncode
    if effective==0 and ((out/'failure.json').exists() or not (out/'metadata.json').exists()):effective=2
    audit_required=a.grasp_policy_input=='uncalibrated' and a.task=='full'
    workflow_path=out/'evaluation/workflow_audit.json'
    verified=json.loads(workflow_path.read_text()).get('protocol_verified',False) if workflow_path.exists() else False
    if effective==0 and audit_required and (audit_returncode!=0 or not verified):effective=2
    (out/'robot_exit.json').write_text(json.dumps({'process_wait_completed':True,
        'returncode':result.returncode,'effective_returncode':effective,'wall_time_s':time.monotonic()-started,
        'execution_code_root':str(frozen),'post_run_audit_returncode':audit_returncode,'interruption_signal':interruption_signal},indent=2))
    (out/'status.json').write_text(json.dumps({'state':'interrupted' if interruption_signal else ('completed' if effective==0 else 'failed'),
        'workflow_audit_required':audit_required,'workflow_verified':verified if audit_required else None,
        'asset_quality_accepted':None}))
    retire_execution_copy(out)
    print(json.dumps({'output':str(out),'returncode':effective}));return effective


if __name__=='__main__':raise SystemExit(main())
