"""Frozen multi-object generation, independent baseline preparation, then scoring.

No result-dependent retry, object replacement or method change. The enclosing
run_frozen_job keeps this dispatcher and every dispatched method on one source
snapshot. Offline reference access begins only after all generation is terminal.
"""
from _bootstrap import ROOT
import argparse,concurrent.futures,hashlib,json,os,shutil,subprocess,threading,time
from pathlib import Path
from run_development_cohort import PY,run_case,save
from runtime.transport_failure import connection_failure

TERMINAL={'completed','failed','incomplete','blocked_preprocessing','blocked_transport'}


def read(path,default=None):
    return json.loads(path.read_text()) if path.exists() else default


def classify_baseline(process,metadata,mesh_exists):
    # Native Procedura can export a valid frozen mesh yet exit 3 at its refinement
    # limit. Do not repeatedly rerun it in search of exit 0 or a better score.
    return dict(state='completed' if mesh_exists else 'failed',
        execution_state=process['state'],upstream_status=metadata.get('episode_status'),
        native_exit_code=metadata.get('exit_code'),mesh_exported=bool(mesh_exists),
        upstream_convergence_claimed=False,quality_accepted=None)


def validate_protocol(protocol,source):
    if protocol.get('state')!='frozen':raise ValueError('Explicit frozen protocol is required')
    cohort=read(source/'cohort.json')
    if hashlib.sha256((source/'cohort.json').read_bytes()).hexdigest()!=protocol['capture_cohort_sha256']:
        raise ValueError('Capture cohort changed after freeze')
    if [r['id'] for r in cohort['objects']]!=protocol['test_object_ids']:
        raise ValueError('Object order or membership changed')
    for name,digest in protocol.get('method_source_sha256',{}).items():
        if hashlib.sha256((ROOT/name).read_bytes()).hexdigest()!=digest:
            raise ValueError('Frozen method source changed: '+name)
    for item in protocol['raw_sensor_manifest']:
        for path,digest in item['files_sha256'].items():
            if hashlib.sha256(Path(path).read_bytes()).hexdigest()!=digest:
                raise ValueError('Frozen sensor file changed: '+path)
    return cohort


def generation(root,protocol_path,workers,resume_serialization=False,continuation_id='recovery'):
    protocol=read(protocol_path);source=Path(protocol['capture_source']);cohort=validate_protocol(protocol,source)
    root.mkdir(parents=True,exist_ok=True)
    if (root/'protocol.json').exists() and (root/'protocol.json').read_bytes()!=protocol_path.read_bytes():
        raise ValueError('Existing run has a different protocol')
    if protocol_path.resolve()!=root/'protocol.json':shutil.copy2(protocol_path,root/'protocol.json')
    save(root/'cohort.json',dict(cohort,formal_test=True,generation_locked=False,protocol=str(root/'protocol.json')))
    stop=threading.Event();objects=cohort['objects']
    def hold(evidence):
        stop.set();save(root/'dispatch_hold.json',evidence)
        save(root/'ours50/dispatch_hold.json',evidence)
    def stopped():return stop.is_set() or (root/'dispatch_hold.json').exists()
    def preparation(item):
        identity=item['id'];case=root/'baselines'/identity;status=case/'preprocessing_status.json'
        old=read(status,{})
        if old.get('state') in TERMINAL:return old
        if stopped():return dict(object=identity,state='not_started_dispatch_hold')
        save(status,dict(object=identity,state='running'))
        try:
            result=run_case(case,'preprocessing',[PY,ROOT/'scripts/prepare_formal_baseline_inputs.py',
                '--inputs',source/identity/'sensor_inputs/inputs.json','--output',case/'preprocessing','--device','cuda:2'],'cuda:2')
            row=read(case/'preprocessing/status.json',dict(state='failed',error='Preprocessor produced no terminal record'))
            row.update(object=identity,execution_state=result['state'])
        except Exception as error:row=dict(object=identity,state='failed',error=f'{type(error).__name__}: {error}')
        save(status,row);return row
    def prepare_all():
        with concurrent.futures.ThreadPoolExecutor(max_workers=1) as pool:
            return list(pool.map(preparation,objects))
    def ours():
        stage='ours_cohort_'+continuation_id if resume_serialization else 'ours_cohort'
        result=run_case(root,stage,[PY,ROOT/'scripts/run_program_development.py','--cohort',source,
            '--output',root/'ours50','--release-protocol',root/'protocol.json','--skip-evaluation','--workers',str(workers)],'cuda:3')
        blocked=root/'ours50/dispatch_hold.json'
        if blocked.exists():hold(read(blocked))
        return result
    def baseline(item,method):
        identity=item['id'];case=root/'baselines'/identity;status=case/(method+'_status.json')
        old=read(status,{})
        replay=None
        if resume_serialization and method=='viga' and old.get('state') in {'failed','blocked_transport'}:
            original=Path(old.get('original_attempt',old.get('frozen_output',case/method)));meta=read(original/'metadata.json',{})
            if str(meta.get('error','')).startswith('JSONDecodeError:'):
                # Verify that decoding the existing model answer suffices.
                # No new decision, geometry proposal or extra round is allowed.
                from policy.account_tool_transport import function_arguments
                last=max((p for p in (original/'account_calls').iterdir() if p.is_dir()),key=lambda p:int(p.name.split('_')[0]))
                decision=read(last/'decision.json');request=read(last/'upstream_request.json')
                tools={t['function']['name']:t['function'] for t in request['tools']};audit={}
                decoded,removed=function_arguments(decision,tools,audit)
                if not audit.get('serialization_only') or removed:raise ValueError('Not a proven serialization-only continuation')
                replay=original/'account_calls'
                save(case/('viga_compatibility_'+continuation_id+'.json'),dict(original_attempt=str(original),original_status=old,
                    failed_decision=str(last/'decision.json'),failed_decision_sha256=hashlib.sha256((last/'decision.json').read_bytes()).hexdigest(),
                    normalization=audit,decoded_arguments_sha256=hashlib.sha256(json.dumps(decoded,sort_keys=True).encode()).hexdigest(),
                    rule='Replay all previous decisions only if request context and image bytes are identical; retain original ten-round budget',
                    original_attempt_preserved=True,GT_seen=False,extra_sampling=False))
        if old.get('state') in TERMINAL and replay is None:return old
        while True:
            if stopped():return dict(object=identity,method=method,state='not_started_dispatch_hold')
            prep=read(case/'preprocessing_status.json',{})
            if prep.get('state') in TERMINAL:break
            time.sleep(2)
        if prep['state']!='completed':
            row=dict(object=identity,method=method,state='blocked_preprocessing',error=prep.get('error'),mesh_exported=False)
            save(status,row);return row
        save(status,dict(object=identity,method=method,state='running'));started=time.monotonic()
        try:
            package=Path(prep['package']);output=case/method
            stage=method
            if method=='viga':
                if replay is not None:output=replay.parent.with_name(replay.parent.name+'_'+continuation_id);stage=output.name
                command=[PY,ROOT/'scripts/viga_upstream_reconstruct.py','--source',package,'--output',output,'--max-rounds','10','--gpu','1']
                if replay is not None:command.extend(['--replay-prefix',replay])
            else:
                command=[PY,ROOT/'scripts/procedura_reconstruct.py','--source',package,'--output-dir',output,
                    '--frozen-package','--views','12','--max-rounds','4']
            result=run_case(case,stage,command,'cuda:2');meta=read(output/'metadata.json',{})
            row=dict(object=identity,method=method,**classify_baseline(result,meta,(output/'mesh.ply').exists()),
                generation_elapsed_s=time.monotonic()-started,preprocessing_elapsed_s=prep['elapsed_s'],
                model_calls=meta.get('model_calls'),frozen_output=str(output))
            if replay is not None:row.update(original_attempt=str(replay.parent),replayed_prefix=True,original_cost_retained=True)
            evidence=connection_failure(output)
            transport_error=str(meta.get('error',''))
            if any(message in transport_error for message in ('JSONDecodeError:','Only a final code string can be normalized',
                    'No bare code quotes found','No Python code string to normalize','Saved prefix request differs','Saved prefix image evidence differs',
                    'Saved tool evidence')):
                evidence=dict(kind='tool_serialization_or_replay_integrity',detail=transport_error,method_quality_failure=False)
            if evidence:
                row.update(state='blocked_transport',connection_evidence=evidence);hold(row)
        except Exception as error:row=dict(object=identity,method=method,state='failed',error=f'{type(error).__name__}: {error}')
        save(status,row);return row
    def method_all(method):
        with concurrent.futures.ThreadPoolExecutor(max_workers=workers) as pool:
            return list(pool.map(lambda item:baseline(item,method),objects))
    with concurrent.futures.ThreadPoolExecutor(max_workers=4) as pool:
        futures={pool.submit(prepare_all):'preprocessing',pool.submit(ours):'ours',
            pool.submit(method_all,'viga'):'viga',pool.submit(method_all,'procedura'):'procedura'}
        while not all(f.done() for f in futures):
            save(root/'status.json',live_status(root,objects));time.sleep(10)
        results={}
        for future,name in futures.items():
            try:results[name]=future.result()
            except Exception as exc:results[name]=dict(state='dispatcher_failed',error=f'{type(exc).__name__}: {exc}');hold(results[name])
    save(root/'dispatch_results.json',results);status=live_status(root,objects);save(root/'status.json',status)
    if status['all_generation_terminal'] and not stopped():
        frozen={}
        for item in objects:
            identity=item['id'];paths=[root/'ours50'/identity/'ours/mesh.ply']
            for method in ('viga','procedura'):
                case=root/'baselines'/identity;status=read(case/(method+'_status.json'),{})
                paths.append(Path(status.get('frozen_output',case/method))/'mesh.ply')
            prep=read(root/'baselines'/identity/'preprocessing_status.json',{})
            if prep.get('selected_measurement'):paths.append(Path(prep['selected_measurement'])/'candidate.ply')
            for path in paths:
                if path.exists():frozen[str(path)]=hashlib.sha256(path.read_bytes()).hexdigest()
        save(root/'predictions_frozen.json',dict(all_generation_terminal=True,files_sha256=frozen,
            no_quality_based_restarts=True,no_asset_replacements=True,scope='Geometry scoring may begin; no generating process reads reference data'))
        return True
    return False


def live_status(root,objects):
    result={};terminal=True
    for method in ('ours','preprocessing','viga','procedura'):
        rows=[]
        for item in objects:
            identity=item['id'];path=(root/'ours50'/identity/'ours_status.json' if method=='ours'
                else root/'baselines'/identity/(method+'_status.json'))
            row=read(path,dict(object=identity,state='not_started'));rows.append(row)
        states={s:sum(r.get('state')==s for r in rows) for s in sorted({r.get('state') for r in rows})}
        result[method]=dict(total=len(rows),states=states,terminal=sum(r.get('state') in TERMINAL for r in rows))
        terminal &= result[method]['terminal']==len(objects)
    return dict(state='generation_terminal' if terminal else 'dispatch_stopped' if (root/'dispatch_hold.json').exists() else 'running',
        all_generation_terminal=bool(terminal),methods=result,quality_scoring_started=(root/'geometry_results.json').exists())


def evaluate_all(root):
    from evaluate_uncalibrated_benchmark import evaluate
    proof=read(root/'predictions_frozen.json')
    if not proof or not proof['all_generation_terminal']:raise ValueError('All predictions must be frozen before reference access')
    for path,digest in proof['files_sha256'].items():
        if hashlib.sha256(Path(path).read_bytes()).hexdigest()!=digest:raise ValueError('Frozen prediction changed: '+path)
    protocol=read(root/'protocol.json');source=Path(protocol['capture_source']);rows=[]
    for identity in protocol['test_object_ids']:
        case=root/'evaluation'/identity;case.mkdir(parents=True,exist_ok=True)
        shutil.copy2(source/identity/'source_selection.json',case/'source_selection.json')
        prep=read(root/'baselines'/identity/'preprocessing_status.json',{})
        targets={'codex':root/'ours50'/identity/'ours'}
        for method in ('viga','procedura'):
            original=root/'baselines'/identity;status=read(original/(method+'_status.json'),{})
            targets[method]=Path(status.get('frozen_output',original/method))
        if prep.get('selected_measurement'):targets['estimated_tsdf']=Path(prep['selected_measurement'])
        for name,target in targets.items():
            if not (case/name).exists() and target.exists():(case/name).symlink_to(target,target_is_directory=True)
        for method in ('codex','viga','procedura','estimated_tsdf'):
            row=dict(object=identity,method=method,source='YCB' if identity.startswith('ycb_') else 'Fusion360')
            try:
                result=evaluate(case,method,20000)
                row['state']=result['status']
                if result['status']=='no_frozen_output':row.update(surface_mm=None,f2=0.,f5=0.,mesh_exported=False)
                elif result['status']=='evaluated':
                    m=result['rigid_aligned_shape'];row.update(surface_mm=m['symmetric_distance_mm']['mean'],f2=m['fscore_at_2mm'],
                        f5=m['fscore_at_5mm'],precision_2mm=m['precision_at_2mm'],coverage_2mm=m['recall_at_2mm'],mesh_exported=True)
                else:raise ValueError('Missing terminal evidence: '+result['status'])
            except Exception as exc:row.update(state='evaluation_failed',error=f'{type(exc).__name__}: {exc}',surface_mm=None,f2=None,f5=None)
            rows.append(row);save(root/'geometry_results.json',dict(state='running',objects=rows,total_expected=len(protocol['test_object_ids'])*4))
    save(root/'geometry_results.json',dict(state='completed' if not any(r['state']=='evaluation_failed' for r in rows) else 'evaluation_errors',
        objects=rows,total_expected=len(protocol['test_object_ids'])*4,absent_mesh_fscore=0,all_failures_retained=True,
        protocol='Same metric sample-to-triangle and rigid-only alignment for every method; no fitted scale; no reference data during generation'))
    return rows


def main():
    p=argparse.ArgumentParser();p.add_argument('--root',type=Path,required=True);p.add_argument('--protocol',type=Path,required=True)
    p.add_argument('--workers',type=int,default=2);p.add_argument('--evaluate-only',action='store_true')
    p.add_argument('--resume-serialization',action='store_true',help='Audited same-decision continuation after a transport-only normalization repair')
    p.add_argument('--continuation-id',default='recovery',help='Unique stage name for this audited infrastructure continuation')
    a=p.parse_args()
    os.environ['PROCEDURA_CUDA_VISIBLE_DEVICES']='2'
    root=a.root.resolve()
    if not a.continuation_id.replace('_','').isalnum():raise ValueError('Continuation name must contain only letters, digits and underscores')
    if a.evaluate_only or generation(root,a.protocol.resolve(),a.workers,a.resume_serialization,a.continuation_id):
        evaluate_all(root)
        subprocess.run([str(PY),str(ROOT/'scripts/build_formal_reconstruction_report.py'),'--root',str(root)],check=True)
        state=live_status(root,read(root/'cohort.json')['objects'])
        state['state']='completed' if read(root/'geometry_results.json')['state']=='completed' else 'evaluation_errors'
        save(root/'status.json',state)


if __name__=='__main__':main()
