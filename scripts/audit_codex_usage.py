from pathlib import Path
from collections import defaultdict
from datetime import datetime,timezone
import json,argparse,os
from _bootstrap import ROOT
p=argparse.ArgumentParser(description='Read persisted Codex usage without a model request or credentials');p.add_argument('--start',required=True);p.add_argument('--end',required=True);p.add_argument('--parent-thread');p.add_argument('--ephemeral-root',type=Path,action='append',default=[],help='Explicit completed batches whose ephemeral reviews belong to this period; transport files have no trustworthy timestamps');p.add_argument('--output',type=Path,required=True);args=p.parse_args()
root=ROOT;start=args.start;end=args.end;threads={};limits=[];before={}
for f in (Path(os.getenv('CODEX_HOME',str(Path.home()/'.codex')))/'sessions').rglob('*.jsonl'):
 meta=None;model=None
 for line in f.open():
  try:r=json.loads(line)
  except json.JSONDecodeError:continue
  d=r.get('payload',{});t=r.get('timestamp','')
  if r.get('type')=='session_meta':meta=d
  if r.get('type')=='turn_context':model=d.get('model',model)
  if not meta or t[:19]>end:continue
  if r.get('type')!='event_msg' or d.get('type')!='token_count':continue
  if t[:19]<start:
   total=(d.get('info') or {}).get('total_token_usage')
   if total and total.get('total_tokens',0)>before.get(meta['id'],{}).get('total_tokens',0):before[meta['id']]=total
   continue
  if d.get('rate_limits'):
   lim=d['rate_limits'];win=next((lim[k] for k in ['primary','secondary'] if lim.get(k) and lim[k].get('window_minutes')==10080),None)
   if win:limits.append(dict(timestamp=t,used_percent=win['used_percent'],reset=win.get('resets_at'),thread=meta['id']))
  if meta.get('model_provider')!='openai' or not d.get('info'):continue
  total=d['info'].get('total_token_usage')
  if not total:continue
  key=meta['id'];old=threads.get(key)
  if old is None or total['total_tokens']>old['usage']['total_tokens']:
   threads[key]=dict(id=key,cwd=meta.get('cwd',''),model=model,usage=total,timestamp=t,file=str(f))
groups={}
for row in threads.values():
 baseline=before.get(row['id'],{});row['cumulative_usage']=dict(row['usage'])
 row['usage']={k:max(0,v-baseline.get(k,0)) for k,v in row['usage'].items() if isinstance(v,(int,float))}
 row['baseline_before_period']=baseline
 cwd=Path(row['cwd']);name='other_account_sessions'
 if row['id']==args.parent_thread:name='main_conversation'
 elif cwd.is_relative_to(root):
  parts=cwd.relative_to(root).parts;name='/'.join(parts[:3]) if parts and parts[0]=='experiments' else '/'.join(parts[:2])
 g=groups.setdefault(name,dict(sessions=0,models=set(),input_tokens=0,cached_input_tokens=0,output_tokens=0,total_tokens=0));g['sessions']+=1;g['models'].add(row['model'])
 for k in ['input_tokens','cached_input_tokens','output_tokens','total_tokens']:g[k]+=row['usage'].get(k,0)
# These --ephemeral image reviews are absent from the global rollout store.
helpers=[]
for f in sorted({f.resolve() for batch in args.ephemeral_root for f in batch.rglob('*_transport.json')}):
 d=json.loads(f.read_text())
 if d.get('authentication')!='chatgpt':continue
 for u in d.get('reported_terminal_usage',[]):
  name='/'.join(f.relative_to(root).parts[:3]);g=groups.setdefault(name,dict(sessions=0,models=set(),input_tokens=0,cached_input_tokens=0,output_tokens=0,total_tokens=0));g['sessions']+=1;g['models'].add('gpt-6-sol')
  for k in ['input_tokens','cached_input_tokens','output_tokens']:g[k]+=u.get(k,0)
  g['total_tokens']+=u.get('input_tokens',0)+u.get('output_tokens',0);helpers.append(str(f.relative_to(root)))
for g in groups.values():g['models']=sorted(str(x) for x in g['models']);g['uncached_input_tokens']=g['input_tokens']-g['cached_input_tokens']
limits=sorted({(x['timestamp'],x['used_percent']):x for x in limits}.values(),key=lambda x:x['timestamp']);timeline=[]
for r in limits:
 if not timeline or r['used_percent']!=timeline[-1]['used_percent']:timeline.append(r)
report=dict(period_UTC=[start,end],weekly_timeline=timeline,by_task=groups,session_totals=list(threads.values()),ephemeral_sources=helpers,
 scope='Read-only local accounting. Per-thread cumulative counts are deduplicated across resumed logs and the last pre-period count is subtracted. Unreported in-flight usage may be absent. Per-task tokens cannot be converted to weekly percentage. Weekly readings are shared account snapshots. Cached input is included in input_tokens; reasoning is not added again. Explicit ephemeral batches are included in full because their transport files lack reliable timestamps.')
p=args.output;p.parent.mkdir(parents=True,exist_ok=True);p.write_text(json.dumps(report,indent=2));print(json.dumps(dict(output=str(p),account_sessions=len(threads),tasks=len(groups),first_weekly_percent=limits[0]['used_percent'] if limits else None,last_weekly_percent=limits[-1]['used_percent'] if limits else None)))
