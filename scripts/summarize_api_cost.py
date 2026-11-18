"""Summarize recorded provider usage without estimating missing tokens or price."""
import argparse
from collections import Counter
from datetime import datetime,timezone
import json
from pathlib import Path


def summarize(run, *, state=None):
    run=Path(run);files=[run/name for name in ('preflight_api.jsonl','perception_api.jsonl','agent_api.jsonl','viga_api.jsonl','procedura_api.jsonl')]
    files+=list(run.glob('models/round_*/viga_api.jsonl'))+list(run.glob('models/round_*/part_repairs/request_*/perception_api.jsonl'))
    files+=list(run.glob('part_repairs/request_*/perception_api.jsonl'))
    seen=set();events=[];unparsed=0
    for path in files:
        if not path.exists():continue
        for i,line in enumerate(path.read_text().splitlines()):
            if not line.strip():continue
            try:event=json.loads(line)
            except json.JSONDecodeError:unparsed+=1;continue
            key=event.get('response_id') or (str(path),i)
            if key in seen:continue
            seen.add(key);event['_source']=str(path.relative_to(run));events.append(event)
    roles=Counter();tokens=Counter();failures=0;missing=0
    for event in events:
        roles[event.get('role',event.get('framework','preflight' if 'preflight' in event['_source'] else 'policy'))]+=1
        usage=event.get('usage')
        if usage:
            for key in ('input_tokens','output_tokens','total_tokens'):tokens[key]+=usage.get(key,0) or 0
            tokens['cached_input_tokens']+=(usage.get('input_tokens_details') or {}).get('cached_tokens',0) or 0
        else:missing+=1
        failures+=sum(a.get('status')=='failed' for a in event.get('transport_attempts',[]))
    if state is None:
        state=json.loads((run/'status.json').read_text())['state'] if (run/'status.json').exists() else 'unknown'
    report={'run':run.name,'state':state,'partial':state not in ('completed','failed','stopped','interrupted'),
        'updated_at_utc':datetime.now(timezone.utc).isoformat(),'logical_API_calls_recorded':len(events),
        'roles':dict(roles),'provider_reported_tokens':dict(tokens),'events_without_usage':missing,
        'unparsed_lines':unparsed,'transport_failures_recorded':failures,
        'summed_request_elapsed_s':sum(e.get('elapsed_s',0) or 0 for e in events),
        'scope':'Deduplicated original API event logs, including preflight and part tools. Elapsed sum is not wall-clock duration. Missing usage, in-flight requests and currency cost are not estimated.'}
    (run/'api_cost_summary.json').write_text(json.dumps(report,indent=2));return report


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--run',type=Path,required=True)
    print(json.dumps(summarize(p.parse_args().run),indent=2))
