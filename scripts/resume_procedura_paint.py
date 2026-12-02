"""Resume official Procedura paint without replacing frozen inputs or refined shape."""
from _bootstrap import ROOT
import hashlib,json,os,subprocess,sys,time
from pathlib import Path
from policy.agent_gateway import AgentConfig
from procedura_reconstruct import UPSTREAM, PINNED_COMMIT, SOFTWARE
from evaluation.procedura_assets import export_metric_mesh
from harness.authentication import authentication_mode,harness_config,cli_environment


def main():
    output=Path(sys.argv[1]).resolve()
    meta=json.loads((output/'metadata.json').read_text())
    mode=authentication_mode();cfg=harness_config(mode,'reconstruction')
    if meta['model']!=cfg.model or meta['framework'] not in ('Procedura','Procedura-MV'):
        raise ValueError('Resume must use the original framework and model')
    if subprocess.check_output(['git','rev-parse','HEAD'],cwd=UPSTREAM,text=True).strip()!=PINNED_COMMIT:
        raise ValueError('Procedura revision changed')
    digest=lambda:hashlib.sha256((output/'final.scad').read_bytes()).hexdigest()
    before=digest()
    env=cli_environment(mode) if mode=='chatgpt' else os.environ.copy()
    env.update(OPENAI_API_KEY=cfg.api_key,OPENAI_BASE_URL=cfg.base_url,
        PROCEDURA_MODEL=cfg.model,PROCEDURA_REASONING_EFFORT=cfg.reasoning_effort,
        PROCEDURA_OPENAI_API_STYLE='responses',PROCEDURA_API_AUDIT=str(output/'procedura_api.jsonl'),
        PROCEDURA_BUDGET_PYTHON=sys.executable,PROCEDURA_BUDGET_OUTPUT=str(output),
        PROCEDURA_SENSOR_CONTEXT=str(output/'inputs/native_reference.json'),
        PROCEDURA_BLENDER_PATH=str(SOFTWARE/'blender-4.5.3-linux-x64/blender'),
        OPENSCAD_PATH=str(ROOT/'scripts/openscad_local.sh'),QT_QPA_PLATFORM='offscreen')
    env['PROCEDURA_UPSTREAM']=str(UPSTREAM)
    if mode=='chatgpt':
        env.update(HARNESS_AUTH_MODE=mode,AGENT_MODEL=cfg.model,AGENT_REASONING_EFFORT=cfg.reasoning_effort,
            OPENAI_API_KEY='codex-account-local-transport',OPENAI_BASE_URL='http://127.0.0.1/procedura-account',
            PROCEDURA_OPENAI_API_STYLE='account',PROCEDURA_ACCOUNT_PYTHON=sys.executable,PROCEDURA_ACCOUNT_OUTPUT=str(output))
    env['PYTHONPATH']=str(ROOT/'src')+os.pathsep+env.get('PYTHONPATH','')
    env.setdefault('PROCEDURA_LLM_DEADLINE_MS','600000')
    env.setdefault('PROCEDURA_LLM_TIMEOUT_MS','300000')
    env.setdefault('PROCEDURA_LLM_MAX_ATTEMPTS','2')
    # Keep the existing officially rendered geometry, including all four edits.
    env['LD_LIBRARY_PATH']=str(SOFTWARE.parent/'envs/isaac/lib')+os.pathsep+env.get('LD_LIBRARY_PATH','')
    if env.get('PROCEDURA_CUDA_VISIBLE_DEVICES'):env['CUDA_VISIBLE_DEVICES']=env['PROCEDURA_CUDA_VISIBLE_DEVICES']
    adapter=ROOT/'scripts'/('procedura_account_preload.ts' if mode=='chatgpt' else 'procedura_responses_preload.ts')
    command=[str(SOFTWARE/'bun/bin/bun'),'run','--preload',str(adapter),
        str(ROOT/'scripts/resume_procedura_paint.ts'),str(output)]
    resume={'stage':'official_paint','final_scad_sha256':before,'original_refinement_preserved':True,
        'service_deadline_ms':int(env['PROCEDURA_LLM_DEADLINE_MS']),'authentication':mode,'API_key_used':mode=='api-key'}
    meta.update(episode_status='running',resume=resume)
    (output/'metadata.json').write_text(json.dumps(meta,indent=2))
    start=time.monotonic();warnings=[]
    with subprocess.Popen(command,cwd=UPSTREAM,env=env,stdout=subprocess.PIPE,stderr=subprocess.STDOUT,text=True) as child:
        for line in child.stdout:
            safe=line.replace(cfg.api_key,'[REDACTED]') if cfg.api_key else line;print(safe,end='',flush=True)
            if any(tag in safe for tag in ('WARN:','DEGRADED:','[paint] FAILED:')):warnings.append(safe.strip())
        code=child.wait()
    if digest()!=before:raise RuntimeError('Refined geometry changed during resume')
    result=output/'paint_resume_result.json'
    okay=code==0 and result.exists() and json.loads(result.read_text()).get('ok') and (output/'final_painted.obj').exists()
    meta.update(episode_status='completed' if okay else 'failed',paint_phase='completed' if okay else 'failed',
        appearance_status=('degraded' if warnings else 'generated') if okay else 'incomplete',
        resume_elapsed_s=time.monotonic()-start,resume_warnings=warnings,exit_code=code)
    meta['geometry_conversion']=export_metric_mesh(output,ROOT/'scripts/openscad_local.sh')
    (output/'metadata.json').write_text(json.dumps(meta,indent=2))
    if not okay:(output/'failure.json').write_text(json.dumps({'reason':'procedura_paint_resume_failed','exit_code':code}))
    return 0 if okay else code or 3


if __name__=='__main__':raise SystemExit(main())
