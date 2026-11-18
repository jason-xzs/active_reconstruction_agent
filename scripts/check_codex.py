"""Check the installed Codex CLI and authorized API provider without robot work.

This checks transport only. It is not an implemented robotics harness, a
physical episode, or proof that the model can complete reconstruction.
"""
from _bootstrap import ROOT
import argparse
import json
import os
from pathlib import Path
import shutil
import subprocess
import time

from runtime.credentials import astra_key
from runtime.request_budget import external_reserve, external_complete


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output',type=Path,required=True)
    parser.add_argument('--model',default='gpt-5.6-sol')
    parser.add_argument('--base-url',default=os.getenv('GPT6_ASTRA_BASE_URL'))
    parser.add_argument('--timeout',type=float,default=150)
    args=parser.parse_args()
    binary=shutil.which('codex')
    if not binary:parser.error('Codex CLI is not installed')
    if not args.base_url:parser.error('Provide --base-url or GPT6_ASTRA_BASE_URL')
    if args.timeout<=0:parser.error('Timeout must be positive')
    key=astra_key()
    output=args.output.resolve();output.mkdir(parents=True,exist_ok=False)
    prompt=('Connectivity check only. Do not use tools, read files, or perform robot actions. '
            'Reply with exactly {"ready":true,"scope":"transport_only"}.')
    settings={'model_provider':'active_reconstruction',
        'model_providers.active_reconstruction.name':'Active reconstruction provider',
        'model_providers.active_reconstruction.base_url':args.base_url,
        'model_providers.active_reconstruction.env_key':'ACTIVE_RECONSTRUCTION_MODEL_KEY',
        'model_providers.active_reconstruction.wire_api':'responses',
        'model_providers.active_reconstruction.request_max_retries':0,
        'model_providers.active_reconstruction.stream_max_retries':0,
        'model_providers.active_reconstruction.supports_websockets':False,
        'model_reasoning_effort':'high'}
    command=[binary,'exec','--ignore-user-config','--skip-git-repo-check','--ephemeral',
        '--json','--sandbox','read-only','--cd',str(output),'--model',args.model,
        '--output-last-message',str(output/'response.json')]
    for name,value in settings.items():command.extend(['-c',name+'='+json.dumps(value)])
    command.append('-')
    environment=dict(os.environ);environment['ACTIVE_RECONSTRUCTION_MODEL_KEY']=key
    reservation=external_reserve(output,'codex_exec_turn_aggregate',
        {'model':args.model,'input':prompt,'max_output_tokens':8192})
    started=time.monotonic();usage=None;passed=False;error=None;returncode=None
    try:
        # Logs have private file permissions. Never print raw provider output
        # on failure; report only the process outcome and allowlisted usage.
        with (output/'events.jsonl').open('w') as events,(output/'stderr.log').open('w') as errors:
            os.chmod(events.name,0o600);os.chmod(errors.name,0o600)
            result=subprocess.run(command,input=prompt,text=True,stdout=events,stderr=errors,
                env=environment,timeout=args.timeout)
        returncode=result.returncode
        for line in (output/'events.jsonl').read_text().splitlines():
            try:row=json.loads(line)
            except json.JSONDecodeError:continue
            if row.get('type')=='turn.completed':usage=row.get('usage')
        response=json.loads((output/'response.json').read_text()) if (output/'response.json').exists() else None
        passed=returncode==0 and response=={'ready':True,'scope':'transport_only'}
    except (OSError,ValueError,subprocess.TimeoutExpired) as exc:
        error=type(exc).__name__
    finally:
        external_complete(output,reservation['index'],received=passed,usage=usage)
    report={'transport':'Codex CLI exec','requested_model':args.model,'reasoning_effort':'high',
        'passed':passed,'returncode':returncode,'error_type':error,
        'elapsed_s':round(time.monotonic()-started,2),'usage':usage,
        'logical_codex_turns':1,'provider_request_count':None,
        'scope':'Transport only; CLI aggregate usage is not an exact HTTP request count.',
        'robot_executed':False,'reconstruction_executed':False,'memory_updated':False}
    (output/'report.json').write_text(json.dumps(report,indent=2))
    print(json.dumps(report))
    return 0 if passed else 2


if __name__=='__main__':raise SystemExit(main())
