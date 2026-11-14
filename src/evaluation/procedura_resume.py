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
    if '--max-steps' in command and command[command.index('--max-steps')+1] != str(rounds):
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
    for name in ('metadata.json','failure.json','plan.json','procedura_api.jsonl'):
        if (output/name).is_file():shutil.copy2(output/name,target/name)
