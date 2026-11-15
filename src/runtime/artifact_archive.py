"""Journaled archival by rename, preserving original bytes and legacy paths."""
import json
import os
from pathlib import Path


def atomic_json(path, data):
    path=Path(path);path.parent.mkdir(parents=True,exist_ok=True)
    temporary=path.with_suffix(path.suffix+'.tmp')
    temporary.write_text(json.dumps(data,ensure_ascii=False,indent=2)+'\n')
    temporary.replace(path)


def validate_moves(root, moves):
    root=Path(root).resolve();sources=[];targets=[]
    for old,new in moves.items():
        source=root/old;target=root/new
        if source.is_symlink():raise ValueError('Archive symlinks separately: '+old)
        if not source.resolve().is_relative_to(root) or not target.resolve().is_relative_to(root/'archive'):
            raise ValueError('Archive move escapes project: '+old)
        if any(source==root/p or source in (root/p).parents or root/p in source.parents
               for p in ('outputs/_control','experiments/procedura')):
            raise ValueError('Protected active/control directory: '+old)
        if not source.exists():raise ValueError('Missing source: '+old)
        if target.exists():raise ValueError('Destination collision: '+new)
        if any(source==p or source in p.parents or p in source.parents for p in sources):
            raise ValueError('Overlapping sources')
        if any(target==p or target in p.parents or p in target.parents for p in targets):
            raise ValueError('Overlapping destinations')
        sources.append(source);targets.append(target)
    # A status flag can be stale; verify live process identity before moving.
    for proc in Path('/proc').glob('[0-9]*'):
        try:args=(proc/'cmdline').read_bytes().replace(b'\0',b' ').decode(errors='replace')
        except (OSError,PermissionError):continue
        if proc.name!=str(os.getpid()) and any(str(source) in args for source in sources):
            raise ValueError('Live process references an archive source: PID '+proc.name)
        # A relative script path does not contain its absolute log path.
        # Check open descriptors too, including our own, before any rename.
        for fd in (proc/'fd').glob('*'):
            try:target=os.readlink(fd)
            except (OSError,PermissionError):continue
            if any(target==str(source) or target.startswith(str(source)+os.sep) for source in sources):
                raise ValueError('Open file belongs to an archive source: PID '+proc.name)
    return list(zip(sources,targets))


def apply_moves(root, moves):
    root=Path(root).resolve();pairs=validate_moves(root,moves)
    index=root/'archive/locations.json'
    data=json.loads(index.read_text()) if index.exists() else {'version':1,'locations':{}}
    journal=root/'archive/move_journal.jsonl'
    journal.parent.mkdir(parents=True,exist_ok=True)
    for (old,new),(source,target) in zip(moves.items(),pairs):
        if old in data['locations'] and data['locations'][old]!=new:raise ValueError('Mapping collision: '+old)
        target.parent.mkdir(parents=True,exist_ok=True)
        # Record mapping before rename: readers prefer the existing original.
        data['locations'][old]=new;atomic_json(index,data)
        with journal.open('a') as log:
            log.write(json.dumps({'from':old,'to':new,'state':'intent'})+'\n');log.flush();os.fsync(log.fileno())
        source.rename(target)
        with journal.open('a') as log:
            log.write(json.dumps({'from':old,'to':new,'state':'done'})+'\n');log.flush();os.fsync(log.fileno())
    return len(pairs)
