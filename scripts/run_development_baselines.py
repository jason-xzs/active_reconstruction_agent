"""Recorded development baselines on one explicitly frozen estimated RGB package."""
from _bootstrap import ROOT
import argparse
import fcntl
import hashlib
import json
from pathlib import Path
import shutil
import time

from run_development_cohort import PY, run_case, save
from runtime.transport_failure import connection_failure


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--cohort',type=Path,required=True);p.add_argument('--output',type=Path,required=True)
    p.add_argument('--method',choices=['viga','procedura'],required=True)
    p.add_argument('--start-index',type=int,default=0,help='Rotate dispatch order; existing jobs are reused and never regenerated')
    p.add_argument('--resume-from',type=Path,help='Preserved outage cohort: Procedura resumes native checkpoints; VIGA records an explicit restart')
    a=p.parse_args();source=a.cohort.resolve();root=a.output.resolve();root.mkdir(parents=True,exist_ok=True)
    objects=json.loads((source/'cohort.json').read_text())['objects'];rows=[]
    if not 0<=a.start_index<len(objects):raise ValueError('Invalid starting object index')
    objects=objects[a.start_index:]+objects[:a.start_index]
    for item in objects:
        transport_gate=root/(a.method+'_transport_block.json')
        if transport_gate.exists():return
        identity=item['id'];case=root/identity;case.mkdir(exist_ok=True);old=source/identity
        lock=(case/(a.method+'_dispatch.lock')).open('a')
        try:fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        except BlockingIOError:
            # Another dispatcher already owns this case. Continue to an
            # unclaimed object instead of letting the two workers converge
            # into a serial queue. The owner retains its existing model run.
            lock.close();continue
        status=case/(a.method+'_status.json')
        if status.exists() and json.loads(status.read_text())['state']=='blocked_transport':
            lock.close()
            save(root/(a.method+'_batch.json'),dict(state='blocked_transport',object=identity,
                reason='Prior outage awaits an explicit recorded recovery; preserve it and stop dispatch'))
            return
        if status.exists() and json.loads(status.read_text())['state'] in ('completed','failed'):
            rows.append(json.loads(status.read_text()));lock.close();continue
        row=dict(object=identity,method=a.method,state='running');save(status,row);start=time.monotonic();started_unix=time.time()
        try:
            package=old/'shared_observations'
            if not (package/'inputs/cameras.json').exists():raise ValueError('Missing frozen shared package')
            rounds=10 if a.method=='viga' else 4
            save(case/(a.method+'_protocol.json'),dict(model='gpt-6-sol',reasoning_effort='medium',authentication='chatgpt',
                source=str(package),input_sha256={str(p.relative_to(package)):hashlib.sha256(p.read_bytes()).hexdigest() for p in sorted((package/'inputs').iterdir()) if p.is_file()},
                max_rounds=rounds,dense_depth_given=False,known_extrinsics_given=False,GT_given=False,
                shared_preprocessing='V17 in-run segmentation and observation-estimated poses/scale; dependency and cost must be reported',
                scope='Local multiview integration; same source RGB observations. Not an unmodified official benchmark or a same-modality comparison with RGB-D Ours.'))
            command=[PY,ROOT/'scripts'/(a.method+'_reconstruct.py'),'--source',package,
                     '--output-dir',case/a.method,'--views','12','--max-rounds',str(rounds)]
            command.append('--estimated-inputs' if a.method=='viga' else '--frozen-package')
            if a.resume_from:
                previous=a.resume_from.resolve()/identity/a.method
                old_meta=json.loads((previous/'metadata.json').read_text())
                if old_meta.get('episode_status')!='failed' or not connection_failure(previous):
                    raise ValueError('Outage recovery requires recorded connection errors in a failed method run')
                native_resume=a.method=='procedura' and (previous/'plan.json').is_file()
                if native_resume:
                    if not (case/a.method).exists():shutil.copytree(previous,case/a.method)
                    command.append('--resume')
                row.update(previous_attempt=str(previous),native_checkpoint_resume=native_resume,
                    previous_attempt_preserved=True,include_previous_attempt_in_cost=True)
                save(case/(a.method+'_recovery.json'),{k:row[k] for k in ('previous_attempt','native_checkpoint_resume','previous_attempt_preserved','include_previous_attempt_in_cost')})
            state=run_case(case,a.method,command)
            row['execution_state']=state['state']
            meta_path=case/a.method/'metadata.json'
            meta=json.loads(meta_path.read_text()) if meta_path.exists() else {}
            row.update(generation_status=meta.get('episode_status'),paint_phase=meta.get('paint_phase'),
                       appearance_status=meta.get('appearance_status'),geometry_exported=(case/a.method/'mesh.ply').is_file())
            if state['state'] not in ('completed','failed'):raise ValueError('Generation not terminal')
            evaluation=case/(a.method+'_evaluation');evaluation.mkdir(exist_ok=False)
            shutil.copy2(old/'source_selection.json',evaluation/'source_selection.json')
            measurement=Path(json.loads((old/'viga_preprocessing.json').read_text())['source'])
            (evaluation/'estimated_tsdf').symlink_to(measurement,target_is_directory=True)
            (evaluation/a.method).symlink_to(case/a.method,target_is_directory=True)
            from evaluate_uncalibrated_benchmark import evaluate
            result=evaluate(evaluation,a.method,20000);save(evaluation/'result.json',result)
            row['geometry_evaluation']=result['status']
            if result['status']=='evaluated':
                m=result['rigid_aligned_shape'];row.update(surface_mm=m['symmetric_distance_mm']['mean'],
                    f2=m['fscore_at_2mm'],f5=m['fscore_at_5mm'])
            if state['state']!='completed':raise ValueError('Generation returned failure; partial geometry retained if present')
            row['state']='completed'
        except Exception as error:
            row.update(state='failed',error=f'{type(error).__name__}: {error}')
            evidence=connection_failure(case/a.method,since_unix=started_unix)
            if evidence:row.update(state='blocked_transport',connection_evidence=evidence,
                method_quality_failure=False,next_action='Confirm account connection, then resume preserved work; do not dispatch more objects during this outage.')
        row['elapsed_s']=time.monotonic()-start;save(status,row);rows.append(row)
        lock.close()
        if row['state']=='blocked_transport':
            save(transport_gate,dict(object=identity,connection_evidence=row['connection_evidence'],
                reason='Stop new dispatch after recorded account connection failure; existing evidence retained'))
            save(root/(a.method+'_batch.json'),dict(state='blocked_transport',objects=rows,total=len(objects),
                remaining_not_attempted=True,reason='Recorded account connection failure; no quota cap added'))
            print(json.dumps(row),flush=True);return
        save(root/(a.method+'_batch.json'),dict(state='running',objects=rows,total=len(objects)))
        print(json.dumps(row),flush=True)
    # A worker may have skipped cases currently owned by another worker.
    # Read the shared case states instead of declaring its own subset done.
    observed=[]
    for item in objects:
        status=root/item['id']/(a.method+'_status.json')
        observed.append(json.loads(status.read_text()) if status.exists() else dict(object=item['id'],state='not_started'))
    complete=all(r['state'] in ('completed','failed') for r in observed)
    save(root/(a.method+'_batch.json'),dict(state='completed' if complete else 'running',objects=observed,total=len(objects),
        terminal_failures=sum(r['state']=='failed' for r in observed),all_failures_retained=True,
        busy_cases_left_with_original_owner=True))


if __name__=='__main__':main()
