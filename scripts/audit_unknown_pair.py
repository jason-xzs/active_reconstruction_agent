"""Audit protocol parity and actual baseline execution, without declaring a winner."""
from _bootstrap import ROOT
import argparse,hashlib,json,zipfile
from pathlib import Path


def read(path):return json.loads(path.read_text()) if path.exists() else {}


def execution_audit(folder):
    manifest=read(folder/'source_manifest.json');protocol=read(folder/'acquisition_protocol.json');exit_record=read(folder/'robot_exit.json')
    result=dict(run=folder.name,terminal=bool(exit_record.get('process_wait_completed')),selector=manifest.get('view_policy'),
        grid_activated=protocol.get('active',False),source_verified=False,actions_verified=False,attempted_candidates=0,
        physical_validity=read(folder/'evaluation/grasp_diagnostic.json').get('grasp_lift_observed'),
        workflow=read(folder/'evaluation/workflow_audit.json').get('protocol_verified'))
    if manifest.get('artifact_role')=='acquisition_only_continuation':
        result.update(artifact_role='acquisition_only_continuation',physical_validity=read(folder/'evaluation/acquisition_fixture_diagnostic.json').get('physical_fixture_valid'),new_grasp_executed=False)
    relative='src/policy/unknown_rotation_grid.py'
    with zipfile.ZipFile(folder/'source_snapshot.zip') as archive:source=archive.read(relative)
    source_hash=hashlib.sha256(source).hexdigest()
    if source_hash!=manifest['files_sha256']['src/policy/unknown_rotation_grid.py']:
        raise ValueError('Frozen policy source hash mismatch')
    result.update(source_verified=True,policy_source_sha256=source_hash)
    if not protocol.get('active'):return result
    frozen={};exec(compile(source,relative,'exec'),frozen)
    RotationGrid=frozen['RotationGrid'];validate_grid_action=frozen['validate_grid_action']
    sidecar=folder/'sensor_views/capture_proprioception.jsonl'
    rows=[json.loads(s) for s in sidecar.read_text().splitlines()]
    capture=next((r for r in rows if r['physics_step']==protocol['activation_step'] and r['task_stage']=='held_inspection'),None)
    if capture is None:raise ValueError('Missing actual robot state at grid activation')
    inputs=read(folder/'unknown_workspace/inputs.json')['records']
    captures=[r for r in rows if r['physics_step']==protocol['activation_step']]
    rgb_paths={r['rgb'] for r in captures}
    saved_rgb={r['rgb'] for r in inputs}
    original=[r for p in sorted((folder/'unknown_workspace').glob('capture_[0-9][0-9].json')) for r in read(p)['views']]
    records=[r for r in original if r['rgb'] in rgb_paths and r['rgb'] in saved_rgb]
    grid=RotationGrid(manifest['view_policy']);grid.capture(records,capture['robot_state'],'held_inspection')
    if not grid.packet()['active']:raise ValueError('Saved activation is not reproducible from frozen policy and observations')
    failures=[]
    for record in read(folder/'actions.json'):
        if record['before']['physics_step']<protocol['activation_step'] or record['action']['tool'] not in ('move_arm','set_gripper'):continue
        try:validate_grid_action(record['action'],grid.packet())
        except ValueError:failures.append(dict(step=record['before']['physics_step'],action=record['action']))
        grid.record_attempt(record['action'],record.get('feedback',{}))
    result.update(source_verified=True,policy_source_sha256=source_hash,actions_verified=not failures,attempted_candidates=len(grid.attempted),
        disallowed_actions=failures,recorded_attempts_match=grid.attempted==protocol['attempted_candidate_ids'])
    return result


def main():
    p=argparse.ArgumentParser();p.add_argument('--agent',type=Path,required=True);p.add_argument('--baseline',type=Path,required=True);p.add_argument('--output',type=Path,required=True);a=p.parse_args()
    folders=[a.agent,a.baseline];manifests=[read(f/'source_manifest.json') for f in folders]
    keys=['model','reasoning_effort','policy','grasp_policy_input','acquisition_space','memory_mode','sensor','initial_condition','iteration_limits','camera_contract','artifact_role','initialization_fixture_sha256']
    parity={k:manifests[0].get(k)==manifests[1].get(k) for k in keys}
    parity['frozen_source_files']=manifests[0].get('files_sha256')==manifests[1].get('files_sha256')
    memory=[read(f/'harness/memory/retrieved_experiences.json') for f in folders]
    parity['retrieved_memory']=bool(memory[0]) and memory[0]==memory[1]
    if manifests[0].get('artifact_role')=='acquisition_only_continuation':
        initial=[read(f/'evaluation/fixture_initial_robot_state.json') for f in folders]
        parity['same_measured_initial_robot_state']=bool(initial[0]) and initial[0]==initial[1]
        seeds=[{p.name:hashlib.sha256(p.read_bytes()).hexdigest() for p in (f/'sensor_views').glob('seed_*')} for f in folders]
        parity['same_real_seed_observations']=bool(seeds[0]) and seeds[0]==seeds[1]
    runs=[execution_audit(f) for f in folders]
    result=dict(parity=parity,runs=runs,all_terminal=all(r['terminal'] for r in runs),
        protocol_pair_verified=all(parity.values()),
        acquisition_policy_comparison_supported=bool(all(parity.values()) and all(r['terminal'] and r['grid_activated'] and r['actions_verified'] and r.get('recorded_attempts_match') and r['attempted_candidates']>=2 and r['physical_validity'] for r in runs)),
        scope='One initial-condition development pair. Same relative rotation-grid generator, not identical physical bootstrap states. No statistical superiority or geometric NBV claim. Failure before grid activation cannot be attributed to the acquisition selector.',
        GT_for_control=False)
    if manifests[0].get('artifact_role')=='acquisition_only_continuation':
        result['scope']='One matched post-grasp acquisition-only development pair. Identical initialized robot state and real seed observations; offline validation of retained holding. NOT a new full-grasp trial or statistical superiority claim. Simulator object state is used only for declared initialization.'
    a.output.write_text(json.dumps(result,indent=2));print(json.dumps(result))


if __name__=='__main__':main()
