"""Freeze one source version and retain every paired acquisition attempt.

R2 compares fixed, angular NBV and model view selection with shared grasp/TSDF.
R3 adds code reconstruction and full-system decisions with explicit settings.
Parallel wall times are not an isolated speed benchmark. No complete-C2 claim.
"""
from _bootstrap import ROOT
import argparse
from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import datetime
import hashlib
import json
import os
from pathlib import Path
import random
import subprocess
import time
from zoneinfo import ZoneInfo

from preflight_runner import snapshot_source, retire_execution_copy
from project_paths import WORKSPACE
from run_sim_benchmarks import plan, reconstruction_environment


def write(path, value):
    temporary = path.with_suffix(path.suffix + '.tmp')
    temporary.write_text(json.dumps(value, ensure_ascii=False, indent=2))
    temporary.replace(path)


def live_run_processes(run, proc_root=Path('/proc')):
    """Match complete argv tokens, avoiding our parent's embedded shell text."""
    target = str(Path(run).resolve()).encode()
    live = []
    for process in proc_root.glob('[0-9]*'):
        try:
            args = (process / 'cmdline').read_bytes().split(b'\0')
        except OSError:
            continue
        if target in args:
            live.append(int(process.name))
    return live


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--config', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--workers', type=int, choices=(1, 2, 3, 4), default=1)
    parser.add_argument('--track',choices=('R2','R3'),default='R2',help='R3 also executes reconstruction, edit/review and independent asset evaluation')
    parser.add_argument('--execute', action='store_true')
    parser.add_argument('--resume', action='store_true', help='Resume the existing frozen plan without rerunning completed acquisitions')
    parser.add_argument('--mark-orphaned-interrupted', action='store_true',
        help='On resume, retain runs with no exit record or live process as infrastructure interruptions; never silently rerun them')
    parser.add_argument('--reserved-test', action='store_true', help='Run all reserved instances under an explicitly frozen R2-only protocol')
    args = parser.parse_args()
    if args.mark_orphaned_interrupted and not args.resume:
        parser.error('--mark-orphaned-interrupted requires --resume')
    out = args.output.resolve(); out.mkdir(parents=True, exist_ok=args.resume)
    config = json.loads((out / 'protocol.json' if args.resume else args.config).read_text())
    config['asset_root'] = str((ROOT / config.get('asset_root', 'data/benchmarks/ycb_sim_v1/isaac')).resolve())
    if not args.resume:write(out / 'protocol.json', config)
    reserved=args.reserved_test if not args.resume else json.loads((out/'plan.json').read_text()).get('formal_test',False)
    track=json.loads((out/'plan.json').read_text()).get('track','R2') if args.resume else args.track
    if reserved and not (config.get('formal_test_ready') is True and config.get('formal_test_track')==track):
        raise ValueError('Reserved paired testing requires an explicitly finalized protocol for its track')
    reconstruction_settings=reconstruction_environment(config,{}) if track=='R3' else {}
    object_ids=config['reserved_test_ids'] if reserved else config['development_ids']
    if reserved and set(object_ids)&set(config['development_ids']):raise ValueError('Reserved instances overlap development instances')
    jobs = []
    for condition in config['initial_conditions']:
        local = {**config, 'robot_protocol': {**config['robot_protocol'],
            'initial_offset_xy_m': condition['offset_xy_m'], 'initial_yaw_deg': condition['yaw_deg']}}
        for name in object_ids:
            for method in ('fixed', 'angular_nbv', 'agent'):
                stages = plan(local, [name], track, [method], out / condition['id'], 'moving_observer')
                if track=='R3':
                    stages.append(dict(object=name,stage=method+'_cycle_audit',paid=False,
                        argv=[str(WORKSPACE/'omnisugar/envs/viga/bin/python'),str(ROOT/'scripts/audit_online_cycle.py'),
                              '--run',str(out/condition['id']/name/method)]))
                jobs.append(dict(object=name, condition=condition['id'], method=method,
                    run=str(out / condition['id'] / name / method), stages=stages))
    random.Random(20261114).shuffle(jobs)
    if args.resume:
        existing_plan=json.loads((out/'plan.json').read_text())
        if args.workers!=existing_plan['workers']:raise ValueError('Resume must preserve concurrency')
        jobs=existing_plan['jobs']
    else:write(out / 'plan.json', dict(jobs=jobs, workers=args.workers, execution_requested=args.execute,track=track,
        reconstruction_environment=reconstruction_settings,
        formal_test=reserved, isolated_speed_comparison=args.workers == 1,
        scope=('Paired full physical system development evaluation: common sensor, candidate space, measured backend and edit budgets. Fixed/NBV use measured grasp; Agent may select grasp and observations. Asset metrics, cycle audit and failures retained. This does not certify complete C2 or any quality success.' if track=='R3' else
            'Paired reserved instances and predeclared poses; all attempts retained; frozen source, action catalog, budgets, grasp and measured backend. R2 view policy only, without complete C2.' if reserved else 'Paired development objects and predeclared poses; all attempts retained; same frozen source, action catalog, budgets, grasp and measured backend. Agent without complete C2.')))
    if not args.execute:
        return 0
    os.environ['RECONSTRUCTION_WORKSPACE'] = str(WORKSPACE)
    os.environ.setdefault('GPT6_ASTRA_BASE_URL','https://ai2robcowork.site/openai/v1')
    for name in ('AGENT_MODEL', 'AGENT_ACTION_MODEL', 'AGENT_RECONSTRUCTION_MODEL', 'AGENT_PERCEPTION_MODEL'):
        os.environ[name] = config['model']['name']
    for name in ('AGENT_REASONING_EFFORT', 'AGENT_ACTION_REASONING_EFFORT', 'AGENT_RECONSTRUCTION_REASONING_EFFORT', 'AGENT_PERCEPTION_REASONING_EFFORT'):
        os.environ[name] = config['model']['reasoning_effort']
    if args.resume:reconstruction_settings=json.loads((out/'plan.json').read_text()).get('reconstruction_environment',{})
    os.environ.update(reconstruction_settings)
    frozen_job = out / 'frozen_source'
    if args.resume and (frozen_job/'source_manifest.json').exists():
        frozen=Path(json.loads((frozen_job/'source_manifest.json').read_text())['execution_code_root'])
    else:
        if args.resume and any(Path(job['run']).exists() for job in jobs):
            raise ValueError('Cannot choose new source for an existing acquisition; its launch snapshot is required')
        frozen_job.mkdir(exist_ok=True)
        frozen, _ = snapshot_source(frozen_job, [])
        if args.resume:
            write(out/'execution_start.json',dict(prepared_plan_started=True,
                source_manifest=str(frozen_job/'source_manifest.json'),
                scope='Prepared task plan unchanged; source is frozen now, before any acquisition.'))
    write(frozen_job / 'status.json', dict(state='running', planned=len(jobs)))
    hashes = json.loads((frozen_job / 'source_manifest.json').read_text())['files_sha256']
    environment = os.environ.copy()
    environment['OMNI_KIT_ACCEPT_EULA'] = 'YES'
    library = str(WORKSPACE / 'omnisugar/envs/isaac/lib')
    environment['LD_LIBRARY_PATH'] = library + (':' + environment['LD_LIBRARY_PATH'] if environment.get('LD_LIBRARY_PATH') else '')
    results = []

    def run_job(job):
        run = Path(job['run']); run.parent.mkdir(parents=True, exist_ok=True)
        saved=run.parent/(job['method']+'_result.json')
        if args.resume and saved.exists():return json.loads(saved.read_text())
        result = {k: job[k] for k in ('object', 'condition', 'method', 'run')}
        result['stages'] = []
        result['started_at'] = datetime.now(ZoneInfo('Asia/Shanghai')).isoformat()
        for relative, expected in hashes.items():
            if hashlib.sha256((frozen / relative).read_bytes()).hexdigest() != expected:
                raise RuntimeError('Frozen source changed: ' + relative)
        for stage in job['stages']:
            command = [str(frozen / Path(value).relative_to(ROOT))
                       if value.startswith(str(ROOT / 'scripts') + '/') else value
                       for value in stage['argv']]
            log_path = run.parent / (job['method'] + '_' + stage['stage'] + '.log')
            if args.resume and stage['stage']==job['method'] and run.exists():
                while not (run/'robot_exit.json').exists():
                    processes = live_run_processes(run)
                    if not processes:
                        if not args.mark_orphaned_interrupted:
                            raise RuntimeError('Acquisition has no exit record or live process; explicitly retain it as interrupted before resuming')
                        interruption = dict(state='interrupted', reason='process_disappeared_without_exit_record',
                            detected_at=datetime.now(ZoneInfo('UTC')).isoformat(), live_processes=processes,
                            original_artifacts_preserved=True, rerun=False,
                            scope='Infrastructure interruption, not a reconstruction quality verdict; original acquisition was not resumed or retried.')
                        write(run/'interruption.json', interruption)
                        result.update(episode=dict(episode_status='interrupted', failure_reason=interruption['reason']),
                            infrastructure_interruption=interruption, same_frozen_source=(run/'source_manifest.json').exists()
                            and json.loads((run/'source_manifest.json').read_text()).get('files_sha256')==hashes)
                        result['stages'].append(dict(stage=stage['stage'], interrupted=True, exit_code=None))
                        write(saved, result)
                        return result
                    time.sleep(5)
                result['stages'].append(dict(stage=stage['stage'],reused_original_acquisition=True,
                    exit_code=json.loads((run/'robot_exit.json').read_text())['episode_exit_code']))
                continue
            suffix=stage['stage'][len(job['method']):]
            report_names={'_delivery':'delivery/delivery.json','_asset':'asset_evaluation/report.json',
                          '_tsdf':'tsdf_evaluation/report.json','_cycle_audit':'cycle_audit.json'}
            existing_report=run/report_names.get(suffix,'__no_reusable_report__')
            if args.resume and stage['stage']!=job['method'] and existing_report.exists():
                result['stages'].append(dict(stage=stage['stage'],reused_existing_report=str(existing_report)))
                continue
            with log_path.open('w') as log:
                code = subprocess.run(command, cwd=ROOT, env=environment, stdout=log, stderr=subprocess.STDOUT).returncode
            result['stages'].append(dict(stage=stage['stage'], command=command, exit_code=code, log=str(log_path)))
            # Preserve motion failures and still evaluate acquired evidence.
            if not (run / 'metadata.json').is_file():
                break
        for filename, key in [('metadata.json', 'episode'), ('delivery/delivery.json', 'delivery'),
                              ('tsdf_evaluation/report.json', 'evaluation'),
                              ('asset_evaluation/report.json','asset_evaluation'),('cycle_audit.json','cycle_audit')]:
            path = run / filename
            if path.is_file():
                result[key] = json.loads(path.read_text())
        manifest = run / 'source_manifest.json'
        result['same_frozen_source'] = manifest.is_file() and json.loads(manifest.read_text()).get('files_sha256') == hashes
        result['finished_at'] = datetime.now(ZoneInfo('Asia/Shanghai')).isoformat()
        write(run.parent / (job['method'] + '_result.json'), result)
        return result

    with ThreadPoolExecutor(max_workers=args.workers) as pool:
        futures = {pool.submit(run_job, job): job for job in jobs}
        for future in as_completed(futures):
            job = futures[future]
            try:
                result = future.result()
            except Exception as error:
                result = {k: job[k] for k in ('object', 'condition', 'method', 'run')}
                result['orchestration_error'] = type(error).__name__
            results.append(result)
            write(out / 'results.json', results)
            print(json.dumps(dict(ended=len(results), planned=len(jobs), object=job['object'], condition=job['condition'],
                method=job['method'], episode_status=result.get('episode', {}).get('episode_status'),
                asset_available=result.get('delivery', {}).get('asset_available'))), flush=True)
    write(out / 'status.json', dict(state='completed', ended=len(results), planned=len(jobs),
        scope='Orchestration completed; individual task and asset failures remain in results.json.'))
    write(frozen_job / 'status.json', dict(state='completed', ended=len(results), planned=len(jobs)))
    retire_execution_copy(frozen_job)
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
