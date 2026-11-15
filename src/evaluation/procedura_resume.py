"""Validate resumption without regenerating inputs or discarding failed evidence."""
import hashlib
import json
import shutil
from pathlib import Path


def verify_resume(output, source, model, effort, rounds, frozen, reference, assembly, commit):
    output, source = Path(output), Path(source)
    meta = json.loads((output/'metadata.json').read_text())
    expected = dict(source=str(source), model=model, reasoning_effort=effort,
                    frozen_package=frozen, reference_input=reference,
                    assembly_design=assembly, upstream_commit=commit)
    for key, value in expected.items():
        if meta.get(key, False if key == 'frozen_package' else None) != value:
            raise ValueError(f'Resume protocol changed: {key}')
    if meta['episode_status'] not in ('failed', 'prepared'):
        raise ValueError('Resume only a stopped failed/prepared run')
    command = meta.get('command', [])
    original_budget=meta.get('refinement_total_budget',command[command.index('--max-steps')+1] if '--max-steps' in command else rounds)
    if int(original_budget) != rounds:
        raise ValueError('Resume refinement budget changed')
    for base, hashes in ((source, meta['source_hashes']), (output, meta['input_files_sha256'])):
        for name, digest in hashes.items():
            path = base/name
            if not path.resolve().is_relative_to(base.resolve()):
                raise ValueError('Unsafe resume path')
            if hashlib.sha256(path.read_bytes()).hexdigest() != digest:
                raise ValueError(f'Resume input changed: {name}')
    if frozen:
        manifest=json.loads((source/'manifest.json').read_text())
        for name,digest in manifest['files'].items():
            path=source/name
            if not path.resolve().is_relative_to(source.resolve()):raise ValueError('Unsafe source path')
            if hashlib.sha256(path.read_bytes()).hexdigest()!=digest:
                raise ValueError(f'Resume source changed: {name}')
        cal=json.loads((source/'cameras.json').read_text())
        for view in cal['views']:view['raw_context']=view['image']
        brief=(source/'brief.txt').read_text()+'\nThis run uses the attached individual full-resolution views. The montage is only an index. Camera coordinates are METRES; author OpenSCAD in MILLIMETRES.\n'+json.dumps(cal,ensure_ascii=False)
        if brief != (output/'brief.txt').read_text():
            raise ValueError('Resume brief changed')
        if (source/'reference_index.png').read_bytes() != (output/'reference.png').read_bytes():
            raise ValueError('Resume reference changed')
    return meta


def snapshot_attempt(output):
    output=Path(output)
    parent=output/'attempt_history';parent.mkdir(exist_ok=True)
    index=1
    while (parent/str(index)).exists():index+=1
    target=parent/str(index);target.mkdir()
    for name in ('metadata.json','failure.json','plan.json','procedura_api.jsonl','draft.scad'):
        if (output/name).is_file():shutil.copy2(output/name,target/name)
    return target


def resume_refinement_checkpoint(output, archive, total_budget, previous_completed=0):
    """Restore only an upstream-accepted SCAD and spend remaining cycles.

    Native Procedura restarts refinement from draft.scad at cycle one. Preserve
    its interrupted trace, then use the last accepted checkpoint as that seed.
    No geometry is authored by this adapter and completed cycles are not reset.
    """
    output,archive=Path(output),Path(archive)
    summaries=sorted((output/'_refine_steps').glob('step_*/summary.json'))
    if not summaries:return None
    entries=[json.loads(path.read_text()) for path in summaries]
    if [entry['cycle'] for entry in entries]!=list(range(1,len(entries)+1)):
        raise ValueError('Nonconsecutive refinement checkpoints')
    completed=previous_completed+len(entries)
    remaining=total_budget-completed
    if remaining<=0:raise ValueError('No refinement cycles remain; do not reset the budget')
    accepted=[path.parent/'scad.scad' for path,entry in zip(summaries,entries) if entry.get('accepted')]
    seed=accepted[-1] if accepted else output/'draft.scad'
    source=seed.read_bytes();seed_relative=str(seed.relative_to(output))
    if not source.strip():raise ValueError('Empty refinement checkpoint')
    # Move, rather than overwrite, old numbered steps before upstream restarts.
    for name in ('_refine_steps','_agent_compiles','_agent_renders'):
        if (output/name).exists():shutil.move(str(output/name),str(archive/name))
    (output/'draft.scad').write_bytes(source)
    return {'completed_cycles':completed,'remaining_cycles':remaining,
            'seed_checkpoint':seed_relative,'seed_sha256':hashlib.sha256(source).hexdigest(),
            'archive':str(archive),'interrupted_cycle_repeated':True,
            'scope':'Checkpoint continuation, not an uninterrupted method run; no generated parts or images changed by adapter'}
