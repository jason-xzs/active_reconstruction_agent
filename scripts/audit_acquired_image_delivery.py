"""Check requested native photo crops against saved pre-transport requests.

No API, image generation or quality acceptance. Never output image payloads.
"""
from _bootstrap import ROOT
import argparse
import hashlib
import json
from pathlib import Path


def image_hashes(value):
    if isinstance(value,dict):
        if 'sha256_data_url' in value:yield value['sha256_data_url']
        for item in value.values():yield from image_hashes(item)
    elif isinstance(value,list):
        for item in value:yield from image_hashes(item)


def audit(run,tool_names=('inspect_acquired_image',)):
    run=Path(run).resolve();memory=json.loads((run/'generator_memory.json').read_text())
    requests=[]
    for path in sorted((run/'request_audit').glob('*generator*.json')):
        report=json.loads(path.read_text());items=report['request']['input']
        calls={x['call_id'] for x in items if isinstance(x,dict) and x.get('call_id')}
        requests.append(dict(name=path.name,call=report['call'],calls=calls,hashes=set(image_hashes(report))))
    crops=[]
    for i,message in enumerate(memory):
        if not i or message.get('role')!='user' or not isinstance(message.get('content'),list):continue
        tool=memory[i-1]
        if tool.get('role')!='tool' or tool.get('name') not in tool_names:continue
        for part in message['content']:
            if part.get('type')!='image_url':continue
            digest=hashlib.sha256(part['image_url']['url'].encode()).hexdigest()
            subsequent=[r for r in requests if tool['tool_call_id'] in r['calls']]
            first=subsequent[0] if subsequent else None
            crops.append(dict(memory_index=i,tool_name=tool['name'],tool_call_id=tool['tool_call_id'],sha256_data_url=digest,
                next_request=first['name'] if first else None,
                present_in_next_request=digest in first['hashes'] if first else None,
                all_requests_containing_crop=[r['name'] for r in requests if digest in r['hashes']]))
    result=dict(source=str(run),tool_names=list(tool_names),requested_crops=len(crops),
        checked_next_requests=sum(r['present_in_next_request'] is not None for r in crops),
        delivered_in_next_request=sum(r['present_in_next_request'] is True for r in crops),
        missing_from_next_request=sum(r['present_in_next_request'] is False for r in crops),
        crops=crops,API_calls=0,GT_read=False,
        scope='Delivery to the saved pre-transport request only; no claim that the model attended to or correctly used the pixels. A missing later request is unassessed, not failed delivery.')
    return result


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--run',type=Path,required=True)
    p.add_argument('--output',type=Path,required=True)
    p.add_argument('--tools',nargs='+',choices=['inspect_acquired_image','inspect_appearance_pair'],default=['inspect_acquired_image'])
    a=p.parse_args();report=audit(a.run,a.tools)
    a.output.write_text(json.dumps(report,indent=2))
    print(json.dumps({k:v for k,v in report.items() if k!='crops'},indent=2))
