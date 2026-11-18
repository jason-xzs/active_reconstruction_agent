"""Recover only recorded facts needed to evaluate an interrupted RGB episode.

This never resumes simulation, calls an API, or changes the terminal status.
Defaults come from the executed source snapshot, not today's simulation code.
"""
from _bootstrap import ROOT
import argparse
import ast
import hashlib
import json
from pathlib import Path
import zipfile


def launch_options(source, command):
    defaults = {}
    for node in ast.walk(ast.parse(source)):
        if not isinstance(node, ast.Call) or not isinstance(node.func, ast.Attribute):
            continue
        if node.func.attr != 'add_argument' or not node.args:
            continue
        try:
            name = ast.literal_eval(node.args[0])
            value = next(k.value for k in node.keywords if k.arg == 'default')
            defaults[name] = ast.literal_eval(value)
        except (ValueError, TypeError, StopIteration):
            continue
    # argparse uses the last repeated option; launch manifests can contain two.
    for i, token in enumerate(command[:-1]):
        if token.startswith('--') and not command[i+1].startswith('--'):
            defaults[token] = command[i+1]
    return defaults


def recover(run):
    run = Path(run).resolve()
    if (run/'metadata.json').exists():
        raise ValueError('Existing metadata must not be overwritten')
    status = json.loads((run/'status.json').read_text())
    if status['state'] not in ('stopped', 'failed'):
        raise ValueError('Only a terminal interrupted episode can be recovered')
    manifest = json.loads((run/'source_manifest.json').read_text())
    frozen = Path(manifest['execution_code_root'])/'src/simulation.py'
    if frozen.is_file():source_bytes=frozen.read_bytes()
    else:
        with zipfile.ZipFile(run/'source_snapshot.zip') as archive:source_bytes=archive.read('src/simulation.py')
    if hashlib.sha256(source_bytes).hexdigest()!=manifest['files_sha256']['src/simulation.py']:
        raise ValueError('Executed simulation source hash mismatch')
    source=source_bytes.decode()
    options = launch_options(source, manifest['command'])
    observations = [json.loads(s) for s in (run/'observations.jsonl').read_text().splitlines() if s.strip()]
    safety = [json.loads(s) for s in (run/'safety.jsonl').read_text().splitlines() if s.strip()]
    history = json.loads((run/'online_history.json').read_text())
    actions = json.loads((run/'actions.json').read_text())
    if not history or not safety or any(r.get('depth_npy') for r in observations):
        raise ValueError('Requires completed checkpoints, measured states and RGB-only observations')
    held = sum(a.get('tool') == 'capture_verified_view' for a in actions)
    attempts = [a['attempt'] for a in actions if a.get('tool') == 'verify_grasp' and 'attempt' in a]
    asset = None
    if options.get('--asset'):
        from runtime.asset_config import load_asset
        path = Path(options['--asset'])
        asset = load_asset(path if path.is_absolute() else ROOT/path)
    object_name = asset['name'] if asset else options['--object']
    scale = asset['scale'] if asset else float(options.get('--object-scale') or {'cube':.7,'doll':.5,'teddy':1.}[object_name])
    meta = {
        'episode_status':status['state'], 'failure_reason':'interrupted_before_requested_loop_finished',
        'model':manifest.get('model'), 'reasoning_effort':manifest.get('reasoning_effort'),
        'object':object_name, 'object_scale':scale, 'asset':asset,
        'task':options['--task'], 'sensor_mode':options['--sensor-mode'],
        'camera_resolution_pixels':{'width':int(options['--camera-width']),'height':int(options['--camera-height'])},
        'capture_camera':options['--capture-camera'], 'reconstruction_mode':options['--reconstruction-mode'],
        'reconstruction_backend':'VIGA_online', 'online_model_rounds':len(history),
        'model_complete':bool(history[-1]['feedback'].get('complete')),
        'grasp_success':bool(safety[-1].get('grasp_success')),
        'grasp_attempts':attempts, 'explore_views':int(options['--explore-views']),
        'captures':len({(r['step'],r.get('phase')) for r in observations}),
        'capture_count_definition':'all_formal_groups', 'held_views_accepted':held,
        'held_observation_groups':len({r['step'] for r in observations if r.get('phase') == 'held'}),
        'exploration_view_budget_fulfilled':held >= int(options['--explore-views']),
        'last_recorded_simulation_step':max(r['step'] for r in safety),
        'holding_tilt_deg':safety[-1].get('holding_tilt_deg'),
        'holding_yaw_deg':safety[-1].get('holding_yaw_deg'),
        'max_joint_step_rad':float(options['--max-joint-step']),
        'recovered_metadata':True,
        'metadata_provenance':'Terminal partial episode. Executed-source defaults, launch command, formal observations, completed checkpoints and recorded grasp/safety events only. Unknown fields omitted; no missing capture event synthesized. This does not certify safety or asset quality.',
    }
    # dt is used for the display video; recover the explicit frozen constant.
    dt = None
    for node in ast.walk(ast.parse(source)):
        if isinstance(node, ast.Call) and isinstance(node.func, ast.Attribute) and node.func.attr == 'SimulationCfg':
            expression = next((k.value for k in node.keywords if k.arg == 'dt'), None)
            if isinstance(expression, ast.BinOp) and isinstance(expression.op, ast.Div):
                dt = ast.literal_eval(expression.left)/ast.literal_eval(expression.right)
    if dt is None or not 0 < dt < 1:
        raise ValueError('Unknown simulation timestep; do not guess video timing')
    meta['sim_dt'] = dt
    sources = [run/p for p in ('status.json','source_manifest.json','observations.jsonl','safety.jsonl','actions.json','online_history.json')]
    meta['recovery_inputs_sha256'] = {str(p):hashlib.sha256(p.read_bytes()).hexdigest() for p in sources}
    meta['recovery_inputs_sha256']['source_snapshot.zip::src/simulation.py']=hashlib.sha256(source_bytes).hexdigest()
    (run/'metadata.json').write_text(json.dumps(meta,ensure_ascii=False,indent=2)+'\n')
    return meta


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--run', type=Path, required=True)
    args = parser.parse_args()
    result = recover(args.run)
    print(json.dumps({k:result[k] for k in ('episode_status','online_model_rounds','grasp_success','held_views_accepted','model_complete')}))
