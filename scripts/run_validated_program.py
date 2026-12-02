"""Launch the recorded program-construction release, preserving old experiments.

Validation certifies execution checks, not research quality or baseline wins.
The release pointer is separate from immutable source/result snapshots.
"""
from pathlib import Path
import argparse
import hashlib
import json
import os
import subprocess
import sys

ROOT=Path(__file__).resolve().parents[1]

def digest(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()

def validate_release(path):
    release=json.loads(Path(path).read_text())
    # Exported paths are relative to the repository; original absolute paths still work.
    for name in ('source_root','validation','environment'):
        value=Path(release[name]).expanduser()
        release[name]=str(value if value.is_absolute() else ROOT/value)
    for name in ('validation','environment'):
        if digest(release[name])!=release[name+'_sha256']:
            raise ValueError('Recorded release '+name+' changed; validate and record a new release')
    proof=json.loads(Path(release['validation']).read_text())
    if proof['state']!='passed':raise ValueError('Release execution checks have not passed')
    source=Path(release['source_root'])
    for name,expected in proof['production_sha256'].items():
        if digest(source/name)!=expected:raise ValueError('Validated source changed: '+name)
    env=json.loads(Path(release['environment']).read_text())
    if env.get('HARNESS_AUTH_MODE') not in ('chatgpt','api-key'):
        raise ValueError('Recorded release must select chatgpt or api-key authentication')
    if env['AGENT_MODEL']!='gpt-6-sol' or env['AGENT_REASONING_EFFORT']!='medium':
        raise ValueError('Unexpected recorded model configuration')
    workspace=os.environ.get('RECONSTRUCTION_WORKSPACE',str(ROOT.parents[1]))
    env={name:value.replace('${REPOSITORY_ROOT}',str(ROOT)).replace('${RECONSTRUCTION_WORKSPACE}',workspace)
         if isinstance(value,str) else value for name,value in env.items()}
    release['python']=os.environ.get('VIGA_PYTHON') or (sys.executable if release['python']=='python3' else release['python'])
    return release,env

def main(argv=None):
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--release',type=Path,
                        default=Path(os.environ.get('PAMI_PROGRAM_RELEASE',str(ROOT/'configs/active_program_release.json'))),
                        help='Local release record; experiment records are not included in the source-only repository')
    parser.add_argument('--inputs',type=Path,required=True)
    parser.add_argument('--output',type=Path,required=True)
    parser.add_argument('--check-only',action='store_true')
    args=parser.parse_args(argv)
    if not args.release.is_file():
        parser.error('Provide the local release record with --release or PAMI_PROGRAM_RELEASE; '
                     'the source-only repository does not include experiment records')
    release,recorded_env=validate_release(args.release)
    raw=json.loads(args.inputs.read_text())
    if raw.get('camera_extrinsics')!='unknown' or not raw.get('records'):
        raise ValueError('Expected nonempty raw RGB-D input with unknown extrinsics')
    forbidden={'mask','mask_npy','camera_pos_xyz','camera_quat_wxyz','object_pos_xyz','object_quat_wxyz','mesh','GT'}
    for record in raw['records']:
        if forbidden.intersection(record):raise ValueError('Raw-input release does not accept supplied poses, masks or meshes')
        for name in ('rgb','depth_npy'):
            if not Path(record[name]).is_file():raise ValueError('Missing raw observation: '+name)
        if 'intrinsics' not in record:raise ValueError('Missing factory intrinsics')
    output=args.output.resolve();job=output.with_name(output.name+'_execution')
    if output.exists() or job.exists():raise ValueError('Output exists; preserve it and select a new output directory')
    if args.check_only:
        print(json.dumps(dict(state='passed',release=release['name'],authentication=recorded_env['HARNESS_AUTH_MODE'],quality_claim=False,model_requests=0)))
        return 0
    source=Path(release['source_root']);env=dict(os.environ,**recorded_env)
    python=release['python']
    command=[python,str(source/'scripts/run_frozen_job.py'),'--job',str(job),'--perception-device','cpu','--auth',recorded_env['HARNESS_AUTH_MODE'],'--',
             python,str(source/'scripts/codex_raw_reconstruct.py'),'--inputs',str(args.inputs.resolve()),'--output',str(output),
             '--construction-mode','program','--max-versions','6']
    return subprocess.run(command,env=env).returncode

if __name__=='__main__':sys.exit(main())
