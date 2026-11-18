"""Finish post-generation review only; preserve the failed invocation and mesh."""
from _bootstrap import ROOT
import argparse,hashlib,json,subprocess,sys,shutil
from pathlib import Path
p=argparse.ArgumentParser(description=__doc__);p.add_argument('--run',type=Path,required=True);p.add_argument('--reference',type=Path,required=True);a=p.parse_args()
run=a.run.resolve();meta=json.loads((run/'metadata.json').read_text())
if meta.get('completion_reason') not in ('agent_end','iteration_budget') or meta.get('accepted_execution') is None:
    raise ValueError('No completed retained generation to review; do not repeat or invent a model result')
if not (run/'iteration_metrics.json').exists():raise ValueError('Generation finalization did not finish')
checkpoint=run/'renders'/str(meta['accepted_execution'])/'mesh.ply'
digest=lambda p:hashlib.sha256(p.read_bytes()).hexdigest()
before=digest(run/'mesh.ply')
if digest(checkpoint)!=before:raise ValueError('Retained mesh differs from its accepted checkpoint')
history=run/'postprocess_recovery';history.mkdir(exist_ok=False)
for name in ('metadata.json','failure.json'):
    if (run/name).exists():shutil.copy2(run/name,history/name)
with (history/'review.log').open('w') as log:
    subprocess.run([sys.executable,str(ROOT/'scripts/compare_viga.py'),'--run',str(run),'--reference',str(a.reference.resolve())],stdout=log,stderr=log,check=True)
assert digest(run/'mesh.ply')==before
meta.update(episode_status='completed',postprocess_recovery=dict(API_calls=0,geometry_unchanged=True,mesh_sha256=before,
    prior_failure_preserved='postprocess_recovery/failure.json',scope='Recovered failed comparison rendering; no regeneration or candidate reselection'))
meta.pop('error_type',None);(run/'metadata.json').write_text(json.dumps(meta,indent=2))
if (run/'failure.json').exists():(run/'failure.json').unlink()
print(json.dumps(meta['postprocess_recovery']))
