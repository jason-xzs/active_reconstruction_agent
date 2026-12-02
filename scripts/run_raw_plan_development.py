"""Three preregistered development checks of source-only planning from raw observations."""
from _bootstrap import ROOT
import argparse,datetime,hashlib,json,os,shutil,subprocess,sys,time
from pathlib import Path
from runtime.transport_failure import connection_failure


OBJECTS=('ycb_037_scissors','ycb_035_power_drill','fusion_53728_43e862fe')


def save(path,data):
    path.parent.mkdir(parents=True,exist_ok=True)
    temp=path.with_suffix('.tmp');temp.write_text(json.dumps(data,indent=2));temp.replace(path)


def main():
    p=argparse.ArgumentParser(description=__doc__)
    for name in ('root','benchmark','output'):p.add_argument('--'+name,type=Path,required=True)
    p.add_argument('--resume-from',type=Path)
    p.add_argument('--interrupted-job',type=Path)
    a=p.parse_args();root=a.root.resolve();benchmark=a.benchmark.resolve();out=a.output.resolve()
    out.mkdir(parents=True,exist_ok=False)
    source_hashes={str(f.relative_to(ROOT)):hashlib.sha256(f.read_bytes()).hexdigest() for f in
        [ROOT/'scripts/codex_raw_reconstruct.py',ROOT/'scripts/plan_and_construct_parts.py',ROOT/'src/harness/part_plan_input.py',ROOT/'configs/harness_workflows.json']}
    save(out/'protocol.json',dict(created_UTC=datetime.datetime.now(datetime.timezone.utc).isoformat(),objects=list(OBJECTS),
        hypothesis='A source-photo plan made before seeing a measurement partition can improve independent visible units without losing observed shape.',
        selection_reason='Scissors tests the conditional finding, drill tests transfer to another everyday object, assembly D tests transfer to structured geometry and the background-plane workflow.',
        formal_test=False,supplied_mesh=False,supplied_masks=False,supplied_poses=False,GT_online=False,
        independent_inventory_supplied_to_generator=False,generator_planning_call_additional_and_counted=True,
        default_method_replaced=False,max_asset_versions=6,model='gpt-6-sol',reasoning_effort='medium',
        source_sha256=source_hashes,scope='Three-object development variant, not an isolated ablation: v20 tools and source-only planning differ from the v18 raw cohort.'))
    env=dict(os.environ,LD_LIBRARY_PATH='/share/personal/xiangzishang/omnisugar/envs/isaac/lib')
    rows=[]
    previous={r['object']:r for r in json.loads((a.resume_from/'status.json').read_text())['objects']} if a.resume_from else {}
    if a.resume_from:
        old=json.loads((a.resume_from/'protocol.json').read_text())
        if old['source_sha256']!=source_hashes:raise ValueError('Modeling/planning workflow changed; do not silently mix variants')
        save(out/'continuation.json',dict(source=str(a.resume_from.resolve()),interrupted_job=str(a.interrupted_job.resolve()) if a.interrupted_job else None,
            completed_objects_not_repeated=True,planning_calls_not_repeated=True,original_budgets_retained=True))
    def run(script,log,*args):
        with log.open('w') as stream:return subprocess.call([sys.executable,str(ROOT/'scripts'/script),*map(str,args)],
            env=env,stdout=stream,stderr=subprocess.STDOUT)
    def snapshot(state):save(out/'status.json',dict(state=state,total=len(OBJECTS),objects=rows,all_failures_retained=True))
    for identity in OBJECTS:
        prior=previous.get(identity,{})
        if prior.get('state')=='completed':
            rows.append(dict(prior,original_case=prior.get('original_case',str(a.resume_from/identity))));snapshot('running');continue
        case=out/identity;case.mkdir();job=case/'generation';job.mkdir()
        row=dict(object=identity,state='running');rows.append(row);snapshot('running')
        save(job/'status.json',dict(state='running',source_sha256=source_hashes))
        started=time.time()
        if prior.get('state')=='running':
            code=run('recover_raw_reconstruction.py',case/'generation.log','--source',a.resume_from/identity/'ours',
                '--interrupted-job',a.interrupted_job,'--output',case/'ours')
            row['continuation_source']=str(a.resume_from/identity)
        elif prior.get('state')=='failed' and connection_failure(a.resume_from/identity/'ours'):
            code=run('recover_raw_reconstruction.py',case/'generation.log','--source',a.resume_from/identity/'ours','--output',case/'ours')
            row['continuation_source']=str(a.resume_from/identity)
        else:
            code=run('plan_and_construct_parts.py',case/'generation.log','--raw','--inputs',benchmark/identity/'sensor_inputs/inputs.json',
                '--planning',case/'planning','--output',case/'ours')
        save(job/'status.json',dict(state='completed' if code==0 else 'failed',exit_code=code,elapsed_s=time.time()-started,source_sha256=source_hashes))
        try:
            meta=json.loads((case/'ours/metadata.json').read_text())
            row.update(generation_status=meta['episode_status'],selected_asset=meta['selected_asset'],
                constructed_parts=meta['selected_asset_agent_authored_parts'],generation_elapsed_s=time.time()-started)
            if not meta['selected_asset']:
                row.update(state='failed',failure_stage='generation',f2=0,f5=0,surface_mm=None)
            else:
                rc=run('evaluate_raw_construction.py',case/'geometry.log','--run',case/'ours','--job',job,
                    '--benchmark',benchmark,'--object',identity,'--output',case/'evaluation')
                if rc:raise RuntimeError('Geometry evaluation failed; do not count an evaluator exception as a bad prediction')
                metric=json.loads((case/'evaluation/offline_evaluation/codex.json').read_text())['rigid_aligned_shape']
                row.update(surface_mm=metric['symmetric_distance_mm']['mean'],f2=metric['fscore_at_2mm'],f5=metric['fscore_at_5mm'])
                selected=Path(meta['selected_asset']);partition=case/'partition';partition.mkdir()
                for name in ('scene.blend','mesh.obj','components.json'):shutil.copy2(selected/name,partition/name)
                if (selected/'partition.json').exists():shutil.copy2(selected/'partition.json',partition/'partition.json')
                else:
                    components=json.loads((selected/'components.json').read_text())
                    save(partition/'partition.json',dict(parts=[dict(name=c['name'],description=c['name']) for c in components],
                        source=str(selected),GT_read=False,grouping_changed=False))
                semantic=root/'semantic10'/identity
                rc=run('review_frozen_parts.py',case/'review.log','--partition',partition,
                    '--inputs',semantic/'source_photos','--inventory',semantic/'inventory','--generation-job',job,'--output',case/'review')
                if rc:raise RuntimeError('Frozen-inventory evaluation did not complete; retain partial evidence')
                score=json.loads((case/'review/review/summary.json').read_text())
                row.update(state='completed',required_units=score['required_semantic_units'],supported_units=len(score['supported_required_units']),
                    editable_units=len(score['correct_unit_with_four_individual_edit_probes']),human_reviewed=False)
        except Exception as exc:row.update(state='failed',error=type(exc).__name__+': '+str(exc))
        save(case/'status.json',row);snapshot('running');print(json.dumps(row),flush=True)
        if code!=0 or row['state']=='failed':
            network=connection_failure(case,since_unix=started)
            if network:
                save(out/'transport_block.json',dict(object=identity,evidence=network,policy='Stop new dispatch; preserve partial outputs and costs'))
                snapshot('waiting_provider');return
    snapshot('completed')


if __name__=='__main__':main()
