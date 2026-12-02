"""Replay frozen part masks through a candidate diagnostic, with no model calls."""
from _bootstrap import ROOT
import argparse
import hashlib
import json
from pathlib import Path
import os
import subprocess
import sys
import numpy as np


def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--cohort',type=Path,required=True)
    p.add_argument('--script',type=Path,required=True);p.add_argument('--output',type=Path,required=True)
    a=p.parse_args();a.output.mkdir(parents=True,exist_ok=True);rows=[]
    for item in json.loads((a.cohort/'cohort.json').read_text())['objects']:
        workspace=a.cohort/item['id']/'ours/unknown_workspace'
        for source in sorted(workspace.glob('asset_*')):
            if not all((source/name).is_file() for name in ('surface_labels.npz','proposal.json','input_manifest.json')):continue
            manifest=json.loads((source/'input_manifest.json').read_text())
            packages=[d for d in workspace.glob('group_inputs_*') if all((d/name).is_file() and
                hashlib.sha256((d/name).read_bytes()).hexdigest()==expected
                for name,expected in manifest['calibration_sha256'].items())]
            if len(packages)!=1:raise ValueError('Frozen camera/depth package is missing or ambiguous: '+str(source))
            original=json.loads((source/'partition.json').read_text());out=a.output/item['id']/source.name
            out.parent.mkdir(parents=True,exist_ok=True)
            if not (out/'partition.json').exists():
                env=dict(os.environ,HARNESS_AUTH_MODE='chatgpt',OMP_NUM_THREADS='4',
                    PYTHONPATH=str(ROOT/'scripts')+':'+str(ROOT/'src'))
                with out.with_suffix('.log').open('w') as log:
                    subprocess.run([sys.executable,str(a.script.resolve()),'--inputs',str(packages[0].resolve()),
                        '--mesh',original['source'],'--reuse-masks-from',str(source.resolve()),'--output',str(out.resolve())],
                        stdout=log,stderr=subprocess.STDOUT,env=env,check=True)
            revised=json.loads((out/'partition.json').read_text())
            first=np.load(source/'surface_labels.npz');second=np.load(out/'surface_labels.npz')
            identical={key:bool(np.array_equal(first[key],second[key])) for key in ('vertices','faces','labels')}
            if not all(identical.values()):raise ValueError('Coverage diagnostic unexpectedly changed geometry or labels')
            row=dict(object=item['id'],partition=source.name,old_view_count=len(original['unresolved_by_view']),
                new_view_count=len(revised['unresolved_by_view']),old_reasons=original['unresolved_reasons'],
                new_reasons=revised['unresolved_reasons'],unchanged=identical,
                model_calls=revised['model_invocations'],GT_read=revised['GT_read'],candidate=str(out.resolve()))
            rows.append(row);print(json.dumps(row),flush=True)
    report=dict(objects=len({r['object'] for r in rows}),partitions=len(rows),rows=rows,
        newly_recognized_observed_faces=sum(r['old_reasons']['not_visible_in_accepted_depth']-r['new_reasons']['not_visible_in_accepted_depth'] for r in rows),
        interpretation='Corrects feedback about existing observations. Does not itself change geometry, part identity or reconstruction accuracy.',
        diagnostic_candidate_sha256=hashlib.sha256(a.script.read_bytes()).hexdigest())
    (a.output/'summary.json').write_text(json.dumps(report,indent=2))


if __name__=='__main__':main()
