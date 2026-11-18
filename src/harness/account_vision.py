"""Structured image review through the saved Codex account, without an API key.

No local tools are enabled. Inputs and terminal usage are retained; account
transport does not expose individual HTTP requests, so that count stays unknown.
"""
import hashlib
import json
import shutil
import subprocess
from pathlib import Path

from harness.authentication import cli_environment


def account_json(folder, role, prompt, images, schema, config, *, GT_input=False):
    folder=Path(folder);folder.mkdir(parents=True,exist_ok=True)
    final=folder/f'{role}.json'
    if final.exists():raise ValueError('Preserve completed account review: '+str(final))
    binary=shutil.which('codex')
    if not binary:raise RuntimeError('Codex CLI is unavailable')
    schema_path=folder/f'{role}_schema.json';schema_path.write_text(json.dumps(schema,indent=2))
    labelled=prompt+'\nAttached images, in order:\n'+'\n'.join(f'{i+1}: {Path(p).name}' for i,p in enumerate(images))
    (folder/f'{role}_inputs.json').write_text(json.dumps(dict(prompt=prompt,model=config.model,
        reasoning_effort=config.reasoning_effort,images=[dict(path=str(p),sha256=hashlib.sha256(Path(p).read_bytes()).hexdigest()) for p in images],
        schema=schema,GT_input=GT_input,authentication='chatgpt'),indent=2))
    command=[binary,'exec','--ignore-user-config','--skip-git-repo-check','--ephemeral','--json',
        '--sandbox','read-only','--model',config.model,'--output-schema',str(schema_path.resolve()),
        '--output-last-message',str(final.resolve())]
    settings={'model_provider':'openai','forced_login_method':'chatgpt','model_reasoning_effort':config.reasoning_effort,
        'features.shell_tool':False,'features.unified_exec':False}
    for k,v in settings.items():command+=['-c',k+'='+json.dumps(v)]
    for path in images:command+=['--image',str(Path(path).resolve())]
    command+=['-']
    events=folder/f'{role}_cli.jsonl';error=None;code=None
    try:
        with events.open('w') as stdout,(folder/f'{role}_cli.stderr').open('w') as stderr:
            code=subprocess.run(command,input=labelled,text=True,stdout=stdout,stderr=stderr,
                env=cli_environment('chatgpt'),cwd=folder,timeout=1200).returncode
        if code!=0:raise RuntimeError(f'Account review exited {code}; see {events}')
        report=json.loads(final.read_text())
        from jsonschema import validate
        validate(report,schema)
        return report
    except Exception as exc:
        error=dict(type=type(exc).__name__,detail=str(exc)[:500]);raise
    finally:
        usages=[]
        if events.exists():
            for line in events.read_text().splitlines():
                try:row=json.loads(line)
                except ValueError:continue
                if row.get('type')=='turn.completed' and row.get('usage') is not None:usages.append(row['usage'])
        (folder/f'{role}_transport.json').write_text(json.dumps(dict(authentication='chatgpt',API_key_used=False,
            returncode=code,failure=error,provider_requests=None,reported_terminal_usage=usages,
            usage_complete=error is None and bool(usages)),indent=2))
