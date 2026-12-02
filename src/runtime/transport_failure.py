"""Recognize recorded connection failures without calling them modeling failures."""
from pathlib import Path
import json

NETWORK_MARKERS=('workspace routing discovery timed out','workspace routing discovery failed','stream connection failed',
                 'sampling_error=workspace routing','error sending request for url',
                 'stream disconnected - retrying sampling request')


def connection_failure(root, since_unix=None):
    matches=[]
    for p in Path(root).rglob('*'):
        if not p.is_file() or not (p.name.endswith('.stderr') or p.name=='stderr.log'):continue
        if since_unix is not None and p.stat().st_mtime < since_unix:continue
        if p.name.endswith('_cli.stderr'):
            terminal=p.with_name(p.name.removesuffix('_cli.stderr')+'_transport.json')
            if terminal.exists():
                report=json.loads(terminal.read_text())
                if report.get('returncode')==0 and report.get('failure') is None:
                    continue  # A recovered streaming retry did not fail this call.
        text=p.read_text(errors='replace')[-24000:]
        found=[s for s in NETWORK_MARKERS if s in text]
        if found:matches.append(dict(path=str(p),markers=found))
    return matches
