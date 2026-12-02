"""Evaluate terminated native RGB-D runs; privileged capture data is read only here."""
from _bootstrap import ROOT
import argparse
import json
import os
from pathlib import Path
import subprocess
import sys


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--generation-root',type=Path,required=True)
    p.add_argument('--source-root',type=Path,required=True)
    p.add_argument('--output',type=Path,required=True)
    a=p.parse_args();generation=json.loads((a.generation_root/'status.json').read_text())
    if generation['state'] not in ('attempts_finished','failed'):
        raise ValueError('Freeze the native cohort before accessing reference geometry')
    a.output.mkdir(parents=True,exist_ok=False);rows=[]
    state=dict(state='running',objects=rows,GT_only_after_generation=True,
               input_frames_per_object=72,matched_to_12_photo_table=False)
    def save():
        (a.output/'status.json').write_text(json.dumps(state,indent=2))
    save()
    try:
        for identity in ('ycb_035_power_drill','ycb_025_mug','fusion_53728_43e862fe'):
            job=a.generation_root/identity
            if not (job/'process_terminal.json').exists():
                rows.append(dict(object=identity,state='not_run',surface_mm=None,f2=None));save();continue
            case=a.output/'cases'/identity;case.mkdir(parents=True)
            capture=a.source_root/identity/'capture'
            records=(capture/'observations.jsonl').read_text().splitlines()
            if len(records)!=72:raise ValueError('Expected the frozen dense observation sequence')
            (case/'source_selection.json').write_text(json.dumps(dict(source=str(capture.resolve()),
                selected_record_indices=list(range(72)),scope='Offline evaluation only; never supplied to BundleSDF'),indent=2))
            out=a.output/'geometry'/identity
            with (case/'evaluation.log').open('w') as log:
                subprocess.run([sys.executable,str(ROOT/'scripts/evaluate_native_bundlesdf.py'),
                    '--job',str(job),'--case',str(case),'--output',str(out),'--input-regime','dense'],
                    env=dict(os.environ,PYTHONPATH=str(ROOT/'src')+':'+str(ROOT/'scripts')),
                    stdout=log,stderr=log,check=True)
            rows.append(json.loads((out/'result.json').read_text()));save()
        state['state']='completed'
    except Exception as exc:
        state.update(state='failed',error=type(exc).__name__+': '+str(exc));save();raise
    save()


if __name__=='__main__':main()
