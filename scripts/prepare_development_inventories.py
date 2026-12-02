"""Freeze a shared source-photo-only semantic inventory, without any prediction."""
from _bootstrap import ROOT
import argparse
import hashlib
import json
from pathlib import Path
import subprocess
import sys

from run_development_cohort import save


def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--cohort',type=Path,required=True)
    p.add_argument('--output',type=Path,required=True);a=p.parse_args()
    a.output.mkdir(parents=True,exist_ok=True);rows=[]
    for item in json.loads((a.cohort/'cohort.json').read_text())['objects']:
        case=a.output/item['id'];case.mkdir(exist_ok=True);photos=case/'source_photos';photos.mkdir(exist_ok=True)
        records=json.loads((a.cohort/item['id']/'sensor_inputs/inputs.json').read_text())['records'];views=[]
        for record in records:
            source=Path(record['rgb']);target=photos/f'view_{record["id"]}.png'
            if not target.exists():target.symlink_to(source)
            views.append(dict(id=record['id'],image=target.name,sha256=hashlib.sha256(source.read_bytes()).hexdigest()))
        save(photos/'cameras.json',dict(views=views,scope='Raw source RGB only; no masks, poses, mesh, CAD or model output.'))
        inventory=case/'inventory';command=[sys.executable,str(ROOT/'scripts/evaluate_semantic_parts.py'),
            '--inputs',str(photos),'--partition',str(case/'not_supplied'),'--review-packet',str(case/'not_supplied'),
            '--output',str(inventory),'--inventory-only','--protocol',str(ROOT/'configs/evaluation/semantic_parts_v2.json'),
            '--views',*[str(r['id']) for r in records]]
        row=dict(object=item['id'],state='running',source_photos=12,GT_seen=False,prediction_seen=False)
        save(case/'status.json',row)
        with (case/'inventory.log').open('w') as log:result=subprocess.run(command,stdout=log,stderr=subprocess.STDOUT)
        row['state']='completed' if result.returncode==0 else 'failed'
        if result.returncode==0:
            d=json.loads((inventory/'photo_inventory.json').read_text());row.update(targets=len(d['targets']),required_units=sum(u['required'] for u in d['units']),inventory_sha256=hashlib.sha256((inventory/'photo_inventory.json').read_bytes()).hexdigest())
        save(case/'status.json',row);rows.append(row);save(a.output/'status.json',dict(state='running',objects=rows));print(json.dumps(row),flush=True)
    save(a.output/'status.json',dict(state='completed',objects=rows,independent_human_annotation=False,
        scope='One blinded photo-only model inventory per object; same frozen inventory for all output methods.'))


if __name__=='__main__':main()
