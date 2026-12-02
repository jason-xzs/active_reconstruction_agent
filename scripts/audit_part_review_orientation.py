"""Rejudge frozen assets with a predeclared, method-independent complete view set."""
from _bootstrap import ROOT
import argparse
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys
import time


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--protocol',type=Path,required=True)
    p.add_argument('--output',type=Path,required=True)
    p.add_argument('--shard',type=int,default=0)
    p.add_argument('--shards',type=int,default=1)
    a=p.parse_args();a.output.mkdir(parents=True,exist_ok=False)
    protocol=json.loads(a.protocol.read_text());rows=[]
    state=dict(state='running',protocol_sha256=hashlib.sha256(a.protocol.read_bytes()).hexdigest(),
        objects=rows,shard=a.shard,shards=a.shards,generation_calls=0,original_reviews_preserved=True)
    def save():
        tmp=a.output/'status.tmp';tmp.write_text(json.dumps(state,indent=2));tmp.replace(a.output/'status.json')
    for task in protocol['tasks'][a.shard::a.shards]:
        case=a.output/task['id'];case.mkdir()
        row=dict(id=task['id'],object=task['object'],method=task['method'],state='running')
        rows.append(row);save();start=time.monotonic()
        try:
            partition=Path(task['partition']);old=Path(task['previous_score'])
            previous=json.loads(old.read_text())
            digest=lambda path:hashlib.sha256(Path(path).read_bytes()).hexdigest()
            if digest(partition/'mesh.obj')!=previous['prediction_sha256']:
                raise ValueError('Frozen partition differs from the originally scored asset')
            if digest(old)!=task['previous_score_sha256']:
                raise ValueError('Original score changed after audit protocol was frozen')
            command=[sys.executable,str(ROOT/'scripts/review_frozen_parts.py'),
                '--partition',str(partition),'--inputs',task['inputs'],'--inventory',task['inventory'],
                '--generation-job',task['generation_job'],'--output',str(case/'review')]
            with (case/'run.log').open('w') as log:
                subprocess.run(command,env=dict(os.environ,HARNESS_AUTH_MODE='chatgpt'),stdout=log,stderr=log,check=True)
            result=case/'review/review/summary.json';review=json.loads(result.read_text())
            row.update(state='completed',score=str(result.resolve()),
                required=review['required_semantic_units'],
                before_supported=len(previous['supported_required_units']),
                after_supported=len(review['supported_required_units']),
                before_editable=len(previous['correct_unit_with_four_individual_edit_probes']),
                after_editable=len(review['correct_unit_with_four_individual_edit_probes']),
                same_asset=previous['prediction_sha256']==review['prediction_sha256'],
                evidence_version=review['evidence_version'])
        except Exception as exc:
            row.update(state='failed',error=type(exc).__name__+': '+str(exc))
        row['elapsed_s']=time.monotonic()-start
        (case/'status.json').write_text(json.dumps(row,indent=2));save()
    state['state']='completed' if all(r['state']=='completed' for r in rows) else 'partial_failure'
    save()


if __name__=='__main__':main()
