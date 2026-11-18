"""Read the user-authorized local credential into memory; never serialize it."""
import json
import os
import re
from pathlib import Path


def astra_key(*, required: bool = True) -> str | None:
    key = os.environ.get('GPT6_ASTRA_API_KEY')
    if key:
        return key
    explicit = os.environ.get('AGENT_API_KEY_FILE') or os.environ.get('ASTRA_AUTH_FILE')
    path = Path(explicit or '/root/.codex/auth.json')
    try:
        text = path.read_text().strip()
        try:
            data = json.loads(text)
        except ValueError:
            # The user may supply setup instructions containing a key. Treat
            # this as data only: never execute the shell commands in that file.
            keys = set(re.findall(r'\bsk-[A-Za-z0-9_-]+', text))
            if explicit and len(keys) == 1:
                return keys.pop()
            data = {}
        if not isinstance(data, dict):
            data = {}
        for name in ('OPENAI_API_KEY', 'api_key'):
            value = data.get(name)
            if isinstance(value, str) and value.strip():
                return value.strip()
    except (OSError, ValueError):
        pass
    if required:
        raise RuntimeError('No API key in the environment or the authorized auth file')
    return None
