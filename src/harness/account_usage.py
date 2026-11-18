"""Read usage already persisted by Codex; never read credentials or call a model."""
import json
import os
from pathlib import Path


def persisted_usage(thread_id, session_root=None):
    if not thread_id or any(c not in '0123456789abcdef-' for c in thread_id):
        return None
    root=Path(session_root) if session_root else Path(os.getenv('CODEX_HOME',str(Path.home()/'.codex')))/'sessions'
    best=None
    for path in root.rglob('*'+thread_id+'*.jsonl'):
        identity=None
        with path.open() as stream:
            for line in stream:
                try:row=json.loads(line)
                except (ValueError,UnicodeError):continue
                payload=row.get('payload',{})
                if row.get('type')=='session_meta':identity=payload.get('id')
                if identity!=thread_id or row.get('type')!='event_msg' or payload.get('type')!='token_count':continue
                total=(payload.get('info') or {}).get('total_token_usage')
                if total is None:continue
                if best is None or total.get('total_tokens',0)>=best['usage'].get('total_tokens',0):
                    best=dict(thread_id=thread_id,usage=total,rate_limits=payload.get('rate_limits'),
                        timestamp=row.get('timestamp'),source=str(path),
                        scope='Persisted token_count aggregate at handoff. Any unfinished response may remain unreported. Cached input is included in input; reasoning is not added again.')
    return best
