"""Read the user-authorized local credential into memory; never serialize it."""
import json
import os
from pathlib import Path


def astra_key(*, required: bool = True) -> str | None:
    key = os.environ.get('GPT6_ASTRA_API_KEY')
    if key:
        return key
    path = Path(os.environ.get('ASTRA_AUTH_FILE', '/root/.codex/auth.json'))
    try:
        data = json.loads(path.read_text())
        for name in ('OPENAI_API_KEY', 'api_key'):
            value = data.get(name)
            if isinstance(value, str) and value.strip():
                return value.strip()
    except (OSError, ValueError):
        pass
    if required:
        raise RuntimeError('No API key in the environment or the authorized auth file')
    return None
