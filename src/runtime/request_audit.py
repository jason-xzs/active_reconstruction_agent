"""Readable audit of the actual post-compaction model request, without blobs.

The transport constructs requests without credentials/headers. Preserve their
text/tool fields, replace image payloads and encrypted reasoning with hashes.
This is not a byte-identical wire dump or a claim about internal model reasoning.
"""
import hashlib
import json
from pathlib import Path


def redact_binary(value):
    if isinstance(value,dict):
        return {key:({'omitted':'encrypted reasoning','sha256':hashlib.sha256(str(item).encode()).hexdigest()}
                     if key=='encrypted_content' else redact_binary(item)) for key,item in value.items()
                if key.lower() not in ('api_key','authorization','headers')}
    if isinstance(value,list):return [redact_binary(v) for v in value]
    if isinstance(value,str) and value.startswith('data:image/'):
        return {'omitted':'image data URL','sha256_data_url':hashlib.sha256(value.encode()).hexdigest(),
                'encoded_characters':len(value),'media_type':value.split(';',1)[0][5:]}
    return value


def write_request_audit(output,role,call,attempt,request):
    directory=Path(output)/'request_audit';directory.mkdir(exist_ok=True)
    report=dict(role=role,call=call,transport_attempt=attempt,
        request_sha256=hashlib.sha256(json.dumps(request,sort_keys=True,separators=(',',':')).encode()).hexdigest(),
        request=redact_binary(request),
        scope='Actual post-compaction, post-Responses conversion request before transport; readable text and tool schemas retained. Image payloads/encrypted reasoning omitted and hashed. No client, endpoint credentials or headers logged.')
    (directory/f'{call:03d}_{role}_attempt{attempt:02d}.json').write_text(json.dumps(report,indent=2,ensure_ascii=False))
