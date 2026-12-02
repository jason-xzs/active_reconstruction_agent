"""One frozen program-construction cohort with observed-depth feedback."""
from _bootstrap import ROOT
import argparse,concurrent.futures,hashlib,json,os,shutil,threading,time
from pathlib import Path
from run_development_cohort import run_case,PY,save
from runtime.transport_failure import connection_failure


def main():
    p=argparse.ArgumentParser();p.add_argument('--output',type=Path,required=True);p.add_argument('--workers',type=int,default=2)
    p.add_argument('--cohort',type=Path,default=ROOT/'experiments/uncalibrated_loop_v17/development10')
    p.add_argument('--release-protocol',type=Path,help='Explicit frozen protocol required to unlock a reserved test cohort')
    p.add_argument('--skip-evaluation',action='store_true',help='Keep reference access outside generation until all methods have ended')
    a=p.parse_args();root=a.output.resolve();root.mkdir(parents=True,exist_ok=True)
    source=a.cohort.resolve()
    cohort=json.loads((source/'cohort.json').read_text())
    formal=cohort.get('generation_locked',False)
    if formal:
        if not a.release_protocol:raise ValueError('Reserved test cohort requires a frozen release protocol')
        protocol=json.loads(a.release_protocol.read_text())
        if (protocol.get('state')!='frozen' or protocol.get('capture_cohort_sha256')!=hashlib.sha256((source/'cohort.json').read_bytes()).hexdigest()
                or protocol.get('test_object_ids')!=[r['id'] for r in cohort['objects']]
                or protocol.get('ours',{}).get('construction_mode')!='program'):
            raise ValueError('Release protocol does not bind this exact test cohort and program method')
        if not a.skip_evaluation:raise ValueError('Formal generation and evaluation must be separate jobs')
    if not (root/'cohort.json').exists():
        cohort.update(construction_mode='program',depth_dimension_check=True,release='2026-11-21-program-residual-v1',
            scope='Frozen reserved test cohort; no test-score adaptation' if formal else 'Same predeclared development objects, raw inputs, all outcomes retained; not formal test',
            measurement_feedback='Optional estimated-camera depth difference images after authored mesh construction; no fused surface',
            source=str(source),generation_locked=False,formal_test=formal,
            release_protocol=str(a.release_protocol.resolve()) if a.release_protocol else None,
            method=dict(model='gpt-6-sol',reasoning_effort='medium',authentication='chatgpt',max_asset_versions=6))
        save(root/'cohort.json',cohort)
    else:
        recorded=json.loads((root/'cohort.json').read_text())
        if recorded.get('source')!=str(source) or [r['id'] for r in recorded['objects']]!=[r['id'] for r in cohort['objects']]:
            raise ValueError('Existing output belongs to a different frozen cohort')
    stop=threading.Event()
    def one(item):
        identity=item['id'];case=root/identity;case.mkdir(exist_ok=True);status=case/'ours_status.json'
        if status.exists() and json.loads(status.read_text()).get('state') in ('completed','incomplete','failed','blocked_transport'):
            return json.loads(status.read_text())
        if stop.is_set() or (root/'dispatch_hold.json').exists():return dict(object=identity,state='not_started_dispatch_hold')
        row=dict(object=identity,state='running');save(status,row)
        raw=source/identity/'sensor_inputs/inputs.json';started=time.monotonic()
        save(case/'input_identity.json',dict(manifest=str(raw),sha256=hashlib.sha256(raw.read_bytes()).hexdigest(),raw_observations_reused=True))
        state=run_case(case,'ours',[PY,ROOT/'scripts/codex_raw_reconstruct.py','--inputs',raw,'--output',case/'ours',
            '--construction-mode','program','--depth-dimension-check','--max-versions','6'],'cuda:3')
        meta_path=case/'ours/metadata.json';meta=json.loads(meta_path.read_text()) if meta_path.exists() else {}
        row.update(state=meta.get('episode_status','failed'),process_state=state['state'],selected_asset=meta.get('selected_asset'),
            named_parts_exported=meta.get('selected_asset_agent_authored_parts',False),modeling_elapsed_s=meta.get('modeling_elapsed_s',time.monotonic()-started))
        event_path=case/'ours/harness/memory/events.jsonl'
        events=[json.loads(s) for s in event_path.read_text().splitlines()] if event_path.exists() else []
        fits=[e for e in events if e.get('tool')=='fit_program_dimensions' and e.get('kind')=='tool_result']
        row['depth_feedback_completed']=any(e.get('status')=='completed' and
            bool(e.get('result',{}).get('source_residuals',{}).get('views')) for e in fits)
        row['depth_feedback_errors']=[e.get('result',{}).get('reason') for e in fits if e.get('status')=='failed']
        row['depth_feedback_unavailable']=[e['result'] for e in fits
            if e.get('result',{}).get('depth_feedback_available') is False]
        evidence=connection_failure(case/'ours')
        if row['state']!='completed' and evidence:
            row.update(state='blocked_transport',connection_evidence=evidence);stop.set();save(root/'dispatch_hold.json',dict(cause='provider_transport',**row))
        save(status,row);print(json.dumps(row),flush=True);return row
    with concurrent.futures.ThreadPoolExecutor(max_workers=a.workers) as pool:
        rows=list(pool.map(one,cohort['objects']))
    all_attempted=all(r['state'] in ('completed','failed','incomplete') for r in rows)
    save(root/'status.json',dict(state='terminal' if all_attempted else 'dispatch_stopped',objects=rows))
    if a.skip_evaluation:return
    # Never expose evaluation data to a running model. Each child has ended here.
    import subprocess
    for row in rows:
        case=root/row['object']
        if not row.get('selected_asset') or (case/'evaluation/summary.json').exists():continue
        with (case/'evaluation.log').open('a') as log:
            code=subprocess.call([str(PY),str(ROOT/'scripts/evaluate_raw_construction.py'),'--run',str(case/'ours'),
                '--job',str(case/'ours_execution'),'--benchmark',str(source),'--object',row['object'],
                '--output',str(case/'evaluation')],stdout=log,stderr=log)
        row['evaluation_exit_code']=code
    save(root/'status.json',dict(state='terminal' if all_attempted else 'dispatch_stopped',objects=rows))


if __name__=='__main__':main()
