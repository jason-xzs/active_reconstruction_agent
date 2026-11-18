"""Run single-camera episodes from immutable source, including lazy imports."""
from _bootstrap import ROOT
from project_paths import WORKSPACE
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys


def validate_child(output):
    output = Path(output)
    manifest = json.loads((output / 'source_manifest.json').read_text())
    if Path(manifest['execution_code_root']).resolve() != ROOT.resolve():
        raise ValueError('Frozen child must execute the recorded private source tree')
    script = ROOT / 'scripts/run_single_rgbd_sim.py'
    if hashlib.sha256(script.read_bytes()).hexdigest() != manifest['files_sha256']['scripts/run_single_rgbd_sim.py']:
        raise ValueError('Frozen single-camera entry point differs from launch manifest')
    if json.loads((output / 'status.json').read_text())['state'] != 'running':
        raise ValueError('Frozen child requires an active parent task')


def launch(output, arguments):
    from preflight_runner import snapshot_source, episode_exit_code, retire_execution_copy
    output = Path(output).resolve()
    output.mkdir(parents=True, exist_ok=False)
    (output / 'status.json').write_text(json.dumps({'state': 'running'}))
    command = [sys.executable, str(ROOT / 'scripts/run_single_rgbd_sim.py'), *arguments,
               '--frozen-child']
    # Keep the caller's relative asset paths valid; make the output absolute.
    for index, value in enumerate(command):
        if value == '--output':
            command[index + 1] = str(output)
            break
        if value.startswith('--output='):
            command[index] = '--output=' + str(output)
            break
    code = 3
    try:
        frozen, command = snapshot_source(output, command)
        env = os.environ.copy()
        env['RECONSTRUCTION_WORKSPACE'] = str(WORKSPACE)
        result = subprocess.run(command, env=env)
        code = episode_exit_code(output, result.returncode)
        (output / 'robot_exit.json').write_text(json.dumps({
            'process_wait_completed': True, 'child_exit_code': result.returncode,
            'episode_exit_code': code, 'execution_code_root': str(frozen)}, indent=2))
        return code
    finally:
        (output / 'status.json').write_text(json.dumps({'state': 'completed' if code == 0 else 'failed'}))
        retire_execution_copy(output)
