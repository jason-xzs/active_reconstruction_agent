"""Hold credentials in memory while a failed API preflight awaits an explicit retry."""
from __future__ import annotations

from _bootstrap import ROOT
from project_paths import WORKSPACE

import json
import os
from pathlib import Path
import subprocess
import sys
import time
import shutil
import hashlib
import zipfile
import uuid
from datetime import datetime, timezone


def retire_execution_copy(job: Path) -> dict:
    """Retire a terminal job's private source tree after verifying its archive."""
    job=Path(job).resolve()
    manifest_path=job/'source_manifest.json'
    if not manifest_path.exists():return {'retired':False,'reason':'no_source_manifest'}
    manifest=json.loads(manifest_path.read_text())
    retirement_path=job/'source_retirement.json'
    previous=json.loads(retirement_path.read_text()) if retirement_path.exists() else manifest.get('execution_copy_retired',{})
    if previous.get('retired') and not Path(manifest.get('execution_code_root','/nonexistent')).exists():return previous
    if not (job/'status.json').exists():
        return {'retired':False,'reason':'missing_job_status'}
    state=json.loads((job/'status.json').read_text())['state']
    if state not in ('completed','failed','stopped','interrupted'):
        return {'retired':False,'reason':'job_not_terminal'}
    frozen=Path(manifest.get('execution_code_root','/nonexistent'))
    if frozen.parent!=ROOT/'.runtime' or frozen.is_symlink() or not frozen.is_dir():
        return {'retired':False,'reason':'not_private_runtime_copy'}
    # Also check descendants still completing post-processing.
    for proc in Path('/proc').iterdir():
        if not proc.name.isdigit():continue
        try:command=(proc/'cmdline').read_bytes()
        except OSError:continue
        if str(frozen).encode() in command:
            return {'retired':False,'reason':'source_still_in_use'}
    try:
        with zipfile.ZipFile(job/'source_snapshot.zip') as archive:
            for name,expected in manifest['files_sha256'].items():
                path=frozen/name
                if (not path.is_file() or hashlib.sha256(path.read_bytes()).hexdigest()!=expected
                        or hashlib.sha256(archive.read(name)).hexdigest()!=expected):
                    return {'retired':False,'reason':'source_or_archive_mismatch','file':name}
    except (OSError,KeyError,zipfile.BadZipFile) as exc:
        return {'retired':False,'reason':type(exc).__name__}
    proof={'retired':True,'verified_before_retirement':True,
        'retired_at_utc':datetime.now(timezone.utc).isoformat(),
        'source_archive':str(job/'source_snapshot.zip'),
        'scope':'Executed files matched the launch archive before removal. Historical verification; no live-checkout equality claim.'}
    # Keep launch bytes immutable: downstream records can bind this manifest.
    temporary=retirement_path.with_suffix('.tmp')
    temporary.write_text(json.dumps(proof,indent=2)+'\n');temporary.replace(retirement_path)
    shutil.rmtree(frozen)
    link=job/'source_code'
    if link.is_symlink():link.unlink()
    return proof


def snapshot_source(job: Path, command: list[str]) -> tuple[Path, list[str]]:
    """Execute frozen source bytes; keep large assets/dependencies shared.

    Disposable execution copies live in .runtime, never beside the project.
    Installed dependencies use the explicit RECONSTRUCTION_WORKSPACE anchor.
    Credentials and machine environment files are never copied or archived.
    """
    paths = sorted(set(
        list((ROOT/'src').rglob('*.py')) + list((ROOT/'scripts').glob('*.py')) +
        list((ROOT/'scripts').glob('*.ts')) + list((ROOT/'scripts').glob('*.sh')) + list((ROOT/'configs/evaluation').glob('*.json')) +
        list((ROOT/'prompts').glob('*.txt')) + list((ROOT/'prompts').glob('*.py')) + list(ROOT.glob('requirements*.txt')) +
        [ROOT/'run.sh', ROOT/'configs/perception_models.json',ROOT/'configs/harness_workflows.json',ROOT/'configs/research_contract.json']))
    runtime=ROOT/'.runtime';runtime.mkdir(exist_ok=True)
    frozen=runtime/uuid.uuid4().hex
    frozen.mkdir(mode=0o700)
    hashes = {}
    with zipfile.ZipFile(job/'source_snapshot.zip', 'w', zipfile.ZIP_DEFLATED) as archive:
        for path in paths:
            data = path.read_bytes(); relative = str(path.relative_to(ROOT))
            hashes[relative] = hashlib.sha256(data).hexdigest()
            archive.writestr(relative, data)
            destination=frozen/relative;destination.parent.mkdir(parents=True,exist_ok=True)
            destination.write_bytes(data);destination.chmod(0o500 if path.stat().st_mode & 0o111 else 0o400)
    for name in ('assets','vendor','weights','outputs'):
        if (ROOT/name).exists():(frozen/name).symlink_to((ROOT/name).resolve(),target_is_directory=True)
    (job/'source_code').symlink_to(frozen,target_is_directory=True)
    def remap(argument):
        try:relative=Path(argument).relative_to(ROOT)
        except ValueError:return argument
        if not relative.parts or relative.parts[0] not in ('src','scripts'):return argument
        return str(frozen/relative)
    frozen_command=[remap(argument) for argument in command]
    from policy.agent_gateway import AgentConfig
    from harness.authentication import harness_config
    account=os.getenv('HARNESS_AUTH_MODE')=='chatgpt'
    config=harness_config('chatgpt',None) if account else AgentConfig.from_env()
    role_configs={role:harness_config('chatgpt',role) if account else AgentConfig.from_env(role) for role in ('action','perception','reconstruction')}
    from runtime.request_budget import limits,budget_path,budget_view
    ledger=budget_path(job)
    saved_budget=json.loads(ledger.read_text()) if ledger.exists() else None
    (job/'source_manifest.json').write_text(json.dumps({
        'files_sha256': hashes, 'command': command,'executed_command':frozen_command,
        'original_code_root':str(ROOT),'execution_code_root':str(frozen),
        'model':config.model,'reasoning_effort':config.reasoning_effort,
        'models_by_role':{role:{'model':cfg.model,'reasoning_effort':cfg.reasoning_effort} for role,cfg in role_configs.items()},
        'python_request_budget_limits':None if account else (saved_budget['limits'] if saved_budget else limits()),
        'effective_model_request_budget_limits':None if account else (budget_view(saved_budget,config.model)[1] if saved_budget else limits()),
        'python_request_budget_ledger':None if account else str(ledger),
        'method_parameters':{name:os.getenv(name,default) for name,default in {
            'RECONSTRUCTION_GEOMETRY':'code','RGBD_NUMERIC_ONLY':'0','RGBD_INITIAL_APPEARANCE':'none','RGBD_FULL_SHAPE_REVIEW':'0','AGENT_REUSE_EXPLORATION_POLICY':'0','AGENT_EXPLORATION_PROGRAM':'','RGB_MVS_SURFACE':'carving','RGB_MVS_MAX_VIEWS':'24','RGB_MVS_VIEW_SELECTION':'overlap_groups',
            'VIGA_VIEW_SIZE':'320','ONLINE_MODEL_GENERATOR_ROUNDS':'2','OBSERVED_TEXTURE_QUALITY':'legacy','RGB_MVS_TEXTURE':'adaptive_clean','VIGA_RESPONSE_STREAM':'0',
            'PERCEPTION_DEVICE':'cuda:2','RGB_TRACKING_GUARD':'0','RGB_RELOCALIZATION':'0','RGB_CODE_COORDINATE_GUIDES':'0','VIGA_INDEPENDENT_GRAY_REVIEW':'0',
            'RGB_TRACKING_MIN_STEPS':'8','RGB_TRACKING_MOTION_PIXELS':'16',
            'SAM_TEMPORAL_MASKS':'0',
            'TEXTURE_MEASURED_MASK_REPAIR':'0',
            'RGB_MVS_INCREMENTAL_CHAIN':'0',
            'AGENT_SERVICE_RETRY_ATTEMPTS':'0'}.items()},
        'scope': 'Simulation and reconstruction subprocesses execute this frozen project-source copy. Assets, weights, vendor code and installed dependencies remain shared; this is not a hermetic environment. No credentials/environment files included.'
    }, indent=2))
    return frozen,frozen_command


def episode_exit_code(job: Path, child_code: int) -> int:
    """Kit shutdown can exit 0 before Python returns the experiment status."""
    if child_code != 0:
        return child_code
    if (job / "failure.json").exists():
        return 3
    metadata = job / "metadata.json"
    if not metadata.exists():
        return 3
    return 0 if json.loads(metadata.read_text()).get("episode_status") == "completed" else 3


def run_simulation(job: Path, command: list[str]) -> int:
    # Keep this lightweight parent alive to preserve failure status across Kit's
    # native shutdown. Stop signals still reach both via their process group.
    code_root,command=snapshot_source(job, command)
    os.environ['RECONSTRUCTION_WORKSPACE']=str(WORKSPACE)
    child = subprocess.Popen(command,cwd=code_root)
    os.environ.pop("GPT6_ASTRA_API_KEY", None)
    child_code=child.wait()
    code = episode_exit_code(job, child_code)
    # The outer job remains running during postprocessing. Record the joined
    # robot process separately so the finalizer can run before that job exits.
    (job/'robot_exit.json').write_text(json.dumps({'process_wait_completed':True,
        'pid':child.pid,'child_exit_code':child_code,'episode_exit_code':code}))
    batch = ('--reconstruction-mode' in command and
             command[command.index('--reconstruction-mode')+1] == 'batch')
    if code == 0 and batch and '--capture-only' not in command and '--no-api' not in command:
        destination = job/'models/batch'
        python = os.environ.get('VIGA_PYTHON','/share/personal/xiangzishang/omnisugar/envs/viga/bin/python')
        print('[batch] Robot capture finished; starting VIGA with the configured model and Blender.', flush=True)
        result = subprocess.run([python, str(code_root/'scripts/viga_reconstruct.py'),
                                 '--source',str(job),'--output-dir',str(destination)])
        if result.returncode:
            (job/'failure.json').write_text(json.dumps({'reason':'batch_reconstruction_failed'}))
            return result.returncode
        for name in ('mesh.obj','mesh.mtl','mesh.ply','mesh.glb','texture.png','scene.blend',
                     'metrics.json','iterations.mp4','asset_comparison.png','asset_comparison.mp4'):
            if (destination/name).exists():shutil.copy2(destination/name,job/name)
        shutil.copy2(destination/'comparison.png',job/'model_comparison.png')
        meta=json.loads((job/'metadata.json').read_text())
        meta.update(reconstruction_backend='VIGA_batch',batch_model_dir='models/batch',
                    metrics=json.loads((destination/'metrics.json').read_text()))
        (job/'metadata.json').write_text(json.dumps(meta,indent=2))
    if (job/'online_history.json').exists() and (job/'metadata.json').exists():
        python=os.environ.get('VIGA_PYTHON','/share/personal/xiangzishang/omnisugar/envs/viga/bin/python')
        print('[finalize] Preparing causal video and offline metrics for retained online models.',flush=True)
        with (job/'finalize.log').open('ab',buffering=0) as log:
            finished=subprocess.run([python,str(code_root/'scripts/finalize_online.py'),'--run',str(job)],stdout=log,stderr=log)
        if finished.returncode:
            (job/'postprocess_failure.json').write_text(json.dumps({'reason':'offline_finalization_failed','exit_code':finished.returncode}))
            return code or finished.returncode
    return code


def main() -> int:
    job = Path(sys.argv[1])
    command = sys.argv[2:]
    if command[:1] == ["--"]:
        command = command[1:]
    if "--no-api" in command:
        return run_simulation(job, command)
    if os.getenv('AGENT_OFFLINE_ONLY')=='1' and os.getenv('AGENT_PHASE_PROGRAMS') and os.getenv('PERCEPTION_GROUNDING_REFERENCE'):
        # Explicit cached-program experiment: no server probe and no paid
        # fallback. Current images, SAM/depth and physical checks still run.
        (job/'preflight.json').write_text(json.dumps({'state':'offline_cached_program_experiment',
            'server_access_verified':False,'paid_requests_disabled':True,
            'scope':'Known RGB identity cache and hash-bound phase programs; not fresh unseen-object API decisions.'},indent=2))
        return run_simulation(job,command)
    if any(Path(arg).name=='simulation.py' for arg in command):
        from runtime.request_budget import ledger,pregrasp_request_floor,budget_view
        from policy.agent_gateway import AgentConfig
        cached=()
        if os.getenv('AGENT_PHASE_PROGRAMS'):
            cached=json.loads(Path(os.environ['AGENT_PHASE_PROGRAMS']).read_text())['programs'].keys()
        floor=pregrasp_request_floor(cached,bool(os.getenv('PERCEPTION_GROUNDING_REFERENCE')),
                                     os.getenv('RGBD_NUMERIC_ONLY')=='1')
        with ledger(job) as state:
            _,lim,used,_=budget_view(state,AgentConfig.from_env('action').model)
            available=float('inf') if lim['attempts'] is None else lim['attempts']-used['attempts']
        if available<floor:
            (job/'preflight.json').write_text(json.dumps({'state':'insufficient_phase_budget',
                'remaining_attempts':available,'first_pass_pregrasp_request_floor':floor,
                'API_request_sent':False,'scope':'Lower bound includes identity, mask review and camera/grasp decisions. Retries and later reconstruction may need more.'},indent=2))
            print('[preflight] budget cannot cover mandatory initial phases; no request sent.',flush=True)
            return 3
    retry = job / "retry_preflight"
    while True:
        retry.unlink(missing_ok=True)
        # Reload gateway code on retries so repairs do not require key re-entry.
        result = subprocess.run([sys.executable, str(Path(__file__).with_name("astra_preflight.py")), str(job)])
        if result.returncode == 0:
            return run_simulation(job, command)
        if result.returncode == 3:
            return 3  # A spent budget is not a service outage or a retry prompt.
        deadline = time.monotonic() + 1800
        print("[preflight] awaiting --retry for up to 30 minutes; no automatic paid retries.", flush=True)
        while not retry.exists():
            if time.monotonic() >= deadline:
                report_path = job / "preflight.json"
                report = json.loads(report_path.read_text()) if report_path.exists() else {}
                report.update(state="expired")
                report_path.write_text(json.dumps(report, indent=2) + "\n")
                return 2
            time.sleep(0.5)


if __name__ == "__main__":
    raise SystemExit(main())
