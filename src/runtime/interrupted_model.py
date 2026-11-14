"""Select a previously verified retained checkpoint, never an unfinished edit."""
import hashlib
import json
from pathlib import Path


def rendered_initial_code(output,source_manifest):
    output=Path(output);meta=json.loads((output/'metadata.json').read_text())
    if meta.get('episode_status')!='failed' or not (output/'failure.json').exists():raise ValueError('Only failed initial construction can recover')
    if hashlib.sha256(Path(source_manifest).read_bytes()).hexdigest()!=meta['source_observations_sha256']:raise ValueError('Fixture source changed')
    cal=json.loads((output/'inputs/cameras.json').read_text());source=json.loads(Path(source_manifest).read_text())
    if cal.get('retained_scene') or cal['views']!=source['views'][:meta['view_count']]:raise ValueError('Recovery cannot replay incremental edits or changed cameras')
    for name,digest in meta['input_files_sha256'].items():
        if name=='inputs/cameras.json':continue
        path=output/name
        if not path.resolve().is_relative_to(output.resolve()) or hashlib.sha256(path.read_bytes()).hexdigest()!=digest:raise ValueError('Input pixels changed')
    scripts=sorted((output/'scripts').glob('*.py'))
    # A failed renderer/adapter retry can leave another copy of the SAME
    # construction. Different programs could be incremental edits and must
    # never be replayed as an initial construction.
    if not scripts or len({hashlib.sha256(p.read_bytes()).hexdigest() for p in scripts})!=1:
        raise ValueError('Only identical initial construction copies may be replayed')
    import numpy as np
    with np.load(output/'editable_geometry.npz',allow_pickle=False) as data:manifest=json.loads(str(data['manifest']))
    if manifest['export_sha256']!=hashlib.sha256((output/'mesh.ply').read_bytes()).hexdigest() or manifest['scene_sha256']!=hashlib.sha256((output/'scene.blend').read_bytes()).hexdigest():raise ValueError('Rendered checkpoint changed')
    return scripts[0].read_text()


def measurement_only_memory(output, source_manifest):
    """Resume completed read-only tools, never an uncommitted scene mutation."""
    output = Path(output)
    meta = json.loads((output / 'metadata.json').read_text())
    if meta.get('episode_status') != 'failed' or not (output / 'failure.json').is_file():
        raise ValueError('Measurement continuation requires a recorded failed run')
    if hashlib.sha256(Path(source_manifest).read_bytes()).hexdigest() != meta['source_observations_sha256']:
        raise ValueError('Source observations changed since measurement')
    for name, digest in meta['input_files_sha256'].items():
        path = output / name
        unchanged = hashlib.sha256(path.read_bytes()).hexdigest() == digest
        if name == 'inputs/cameras.json' and not unchanged:
            # Older adapter added these renderer-only flags after hashing the
            # inputs. Reconstruct that exact manifest; no view/pose/RGB change
            # can be waived by this compatibility path.
            cal = json.loads(path.read_text())
            if cal.get('solid_tools') is True and cal.get('independent_gray_review_enabled') is False:
                cal.pop('solid_tools'); cal.pop('independent_gray_review_enabled')
                unchanged = hashlib.sha256(json.dumps(cal, indent=2).encode()).hexdigest() == digest
        if path.resolve().is_relative_to(output.resolve()) is False or not unchanged:
            raise ValueError('Measured inputs changed')
    if (output / 'scene.blend').exists() or (output / 'renders').exists() and any((output / 'renders').iterdir()):
        raise ValueError('Use checkpoint recovery for a run with scene executions')
    memory = json.loads((output / 'generator_memory.json').read_text())
    calls = [c for row in memory for c in row.get('tool_calls', [])]
    if not calls or any(c['function']['name'] != 'measure_rgb_landmarks' for c in calls):
        raise ValueError('Only read-only landmark measurements can resume this way')
    responses = {row.get('tool_call_id') for row in memory if row['role'] == 'tool'}
    if any(c['id'] not in responses for c in calls):
        raise ValueError('Measurement tool result is incomplete')
    # Keep the full measurement in rgb_landmarks.json. The continuation needs
    # positions, pixel evidence and uncertainty, not duplicate covariance and
    # camera-coordinate arrays already present in calibration.
    for row in memory:
        if row['role'] != 'tool' or row.get('name') != 'measure_rgb_landmarks':
            continue
        for item in row['content']:
            if item.get('type') != 'text':continue
            report = json.loads(item['text'])
            for landmark in report.get('landmarks', []):
                for field in ('covariance_m2', 'camera_positions_object', 'effective_pixel_sigma_by_view'):
                    landmark.pop(field, None)
            item['text'] = json.dumps(report, separators=(',', ':'))
    return memory


def recovery_checkpoint(source):
    source = Path(source).resolve()
    def read(name):
        return json.loads((source / name).read_text())
    if (source / 'metadata.json').exists() and read('metadata.json').get('episode_status') == 'completed':
        raise ValueError('Use ordinary replay for a completed model cycle')
    if not (source / 'failure.json').is_file():
        raise ValueError('Recovery requires a recorded interrupted model cycle')
    owner = next((p for p in (source, *source.parents) if (p / 'status.json').is_file()), None)
    if owner is None or json.loads((owner / 'status.json').read_text()).get('state') not in ('failed', 'stopped', 'completed'):
        raise ValueError('The owning episode must have ended before static recovery')
    checkpoints, attempts, feedback = read('checkpoints.json'), read('generation_attempts.json'), read('verifications.json')
    if not checkpoints or not attempts or not feedback:
        raise ValueError('No completed generation and verification to recover')
    # Legacy logs persist a generation attempt only after its verifier returns.
    # A baseline re-render precedes those attempts and is not itself verified.
    cursor = int(checkpoints[0].get('source') == 'previous_online_checkpoint_rerender')
    verified_prefix = 0
    verification_count = 0
    for attempt in attempts:
        count = attempt.get('new_rendered_executions')
        nverify = attempt.get('new_verifications')
        if not isinstance(count, int) or count < 0 or not isinstance(nverify, int) or nverify < 0:
            raise ValueError('Ambiguous legacy generation accounting')
        cursor += count
        verification_count += nverify
        if cursor > len(checkpoints) or verification_count > len(feedback):
            raise ValueError('Checkpoint and verification accounting disagree')
        if nverify:
            if not attempt.get('verified'):
                raise ValueError('Verification flag and count disagree')
            verified_prefix = cursor
    if verification_count != len(feedback) or not verified_prefix:
        raise ValueError('Unmapped or missing completed verification')
    retained = [c for c in checkpoints[:verified_prefix] if c.get('accepted') is True]
    if not retained:
        raise ValueError('No retained checkpoint in verified prefix')
    selected = retained[-1]
    execution = selected['execution']
    if not isinstance(execution, int) or execution < 1:
        raise ValueError('Invalid checkpoint execution')
    names = ['inputs/cameras.json', 'checkpoints.json', 'generation_attempts.json', 'verifications.json',
             'failure.json', f'scripts/{execution}.py', f'renders/{execution}/mesh.ply']
    if (source / 'reachable_views.json').exists():
        names.append('reachable_views.json')
    hashes = {name: hashlib.sha256((source / name).read_bytes()).hexdigest() for name in names}
    return {'source': str(source), 'owning_episode': str(owner), 'selected_execution': execution,
            'verified_checkpoint_prefix_length': verified_prefix,
            'discarded_trailing_checkpoint_executions': [c['execution'] for c in checkpoints[verified_prefix:]],
            'last_completed_feedback': feedback[-1], 'source_sha256': hashes,
            'selection_uses_GT': False, 'quality_pass': None,
            'scope': 'Latest retained code covered by a completed verifier call; verification is not a quality pass. '
                     'Static continuation of existing RGB only; the failed robot episode is not resumed or relabeled.'}
