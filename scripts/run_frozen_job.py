"""Run a recorded account-authenticated job from an immutable source snapshot."""
from _bootstrap import ROOT
import argparse
import json
import os
from pathlib import Path
import sys
import time
from preflight_runner import snapshot_source,retire_execution_copy
from runtime.recorded_process import run_recorded
from project_paths import WORKSPACE


def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--job',type=Path,required=True)
    p.add_argument('--perception-device',default='cuda:2');p.add_argument('command',nargs=argparse.REMAINDER)
    a=p.parse_args();command=a.command
    if command and command[0]=='--':command=command[1:]
    if not command:raise ValueError('Missing command')
    job=a.job.resolve();job.mkdir(parents=True,exist_ok=False)
    os.environ.update(HARNESS_AUTH_MODE='chatgpt',AGENT_MODEL='gpt-6-sol',AGENT_REASONING_EFFORT='medium',
        PERCEPTION_DEVICE=a.perception_device)
    frozen,command=snapshot_source(job,command)
    # A cohort can invoke this runner from an already frozen source copy.
    # Shared weights/software stay in the inherited workspace, not its parents.
    env=dict(os.environ,RECONSTRUCTION_WORKSPACE=str(WORKSPACE),
        PYTHONPATH=str(frozen/'src')+':'+str(frozen/'scripts'),OMP_NUM_THREADS='4')
    for key in list(env):
        if any(x in key.upper() for x in ('API_KEY','ASTRA','OPENAI_BASE_URL')):env.pop(key,None)
    start=time.monotonic();state=job/'status.json'
    state.write_text(json.dumps(dict(state='running',command=command)))
    code=1
    try:
        with (job/'run.log').open('w') as log:result,interruption=run_recorded(command,job,log,env,frozen)
        code=result.returncode
        state.write_text(json.dumps(dict(state='interrupted' if interruption or code<0 else 'completed' if code==0 else 'failed',
            exit_code=code,interruption_signal=interruption,elapsed_s=time.monotonic()-start)))
    except BaseException as error:
        state.write_text(json.dumps(dict(state='failed',error=str(error),elapsed_s=time.monotonic()-start)));raise
    finally:print(retire_execution_copy(job),flush=True)
    return code


if __name__=='__main__':sys.exit(main())
