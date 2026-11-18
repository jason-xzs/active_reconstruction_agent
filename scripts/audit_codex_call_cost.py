"""Attribute actual CLI calls to task work, discovery and waiting; no API.

Only the session IDs recorded by this experiment are read. Reasoning transcripts,
image payloads and credentials are not copied to the audit report.
"""
from _bootstrap import ROOT
import argparse,json
from collections import defaultdict
from pathlib import Path


def read_lines(path):
    for line in path.read_text().splitlines():
        try:yield json.loads(line)
        except ValueError:continue


def audit(run,session_root):
    turns=[]
    for folder in sorted((run/'harness').glob('turn_*')):
        ids=[e['thread_id'] for e in read_lines(folder/'events.jsonl') if e.get('type')=='thread.started']
        if not ids:continue
        files=list(session_root.rglob('*'+ids[0]+'.jsonl'))
        if len(files)!=1:
            turns.append({'turn':folder.name,'rollout_available':False});continue
        groups=defaultdict(lambda:dict(requests=0,input_tokens=0,cached_input_tokens=0,output_tokens=0,total_tokens=0))
        category='other';previous=0
        for event in read_lines(files[0]):
            payload=event.get('payload',{});kind=payload.get('type')
            if kind in ('function_call','custom_tool_call'):
                name=payload.get('name','');code=payload.get('input','')
                category=('wait' if name=='wait' else 'discovery' if 'ALL_TOOLS' in code else
                          'task_tool' if 'mcp__active_reconstruction__' in code or 'mcp__active_reconstruction__' in name else 'other')
            if kind!='token_count' or not payload.get('info'):continue
            info=payload['info'];total=info.get('total_token_usage',{}).get('total_tokens',0)
            if total<=previous:continue
            previous=total;usage=info.get('last_token_usage',{});row=groups[category]
            row['requests']+=1
            for key in ('input_tokens','cached_input_tokens','output_tokens','total_tokens'):row[key]+=usage.get(key,0)
        turns.append({'turn':folder.name,'rollout_available':True,'categories':dict(groups)})
    total=defaultdict(lambda:dict(requests=0,input_tokens=0,cached_input_tokens=0,output_tokens=0,total_tokens=0))
    for turn in turns:
        for category,usage in turn.get('categories',{}).items():
            for key,value in usage.items():total[category][key]+=value
    prefix=str(run.resolve());ledger=json.loads((ROOT/'outputs/_control/api_budget.json').read_text())
    rows=[r for r in ledger['requests'] if r['scope_output']==prefix or r['scope_output'].startswith(prefix+'/')]
    exact=[r for r in rows if r['scope_output']==prefix]
    scopes={}
    for r in rows:
        entry=scopes.setdefault(r['scope_output'],{'requests':0,'reported_tokens':0,'unreported_requests':0})
        entry['requests']+=1;entry['reported_tokens']+=r.get('reported_tokens') or 0
        entry['unreported_requests']+=r.get('reported_tokens') is None
    return {'run':str(run),'scope':'CLI invocation attribution, not a monetary bill; total tokens include cached input and replayed context. Ledger also includes perception calls.',
            'ledger':{'requests':len(rows),'reported_tokens':sum(r.get('reported_tokens') or 0 for r in rows),
                      'unreported_requests':sum(r.get('reported_tokens') is None for r in rows)},
            'exact_run_scope':{'requests':len(exact),'reported_tokens':sum(r.get('reported_tokens') or 0 for r in exact),
                               'unreported_requests':sum(r.get('reported_tokens') is None for r in exact)},
            'ledger_scopes':scopes,
            'cli_categories':dict(total),'turns':turns}


def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--run',type=Path,required=True)
    p.add_argument('--session-root',type=Path,default=Path('/root/.codex/sessions'))
    args=p.parse_args();report=audit(args.run.resolve(),args.session_root)
    (args.run/'call_cost_audit.json').write_text(json.dumps(report,indent=2))
    print(json.dumps({k:report[k] for k in ('ledger','cli_categories')}))


if __name__=='__main__':main()
