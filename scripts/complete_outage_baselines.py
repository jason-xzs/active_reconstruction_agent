"""Finish only four missing development baselines, preserving completed work."""
from _bootstrap import ROOT
import argparse,hashlib,json,os,shutil,time
from pathlib import Path
from run_development_cohort import PY,run_case,save
from runtime.transport_failure import connection_failure


def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--root',type=Path,required=True);p.add_argument('--method',choices=['viga','procedura'],required=True)
    p.add_argument('--objects',nargs='+',help='Dispatch independent pending objects without repeating earlier attempts');a=p.parse_args()
    root=a.root.resolve();cohort=root.parent/'uncalibrated_loop_v17/development10';method=a.method
    tasks={'viga':[('ycb_025_mug','generator'),('ycb_024_bowl','fresh')],
           'procedura':[('fusion_53589_3ddda1f8','paint'),('fusion_53728_43e862fe','fresh')]}
    for identity,stage in tasks[method]:
        if a.objects and identity not in a.objects:continue
        case=root/'baseline_completion10'/identity;case.mkdir(parents=True,exist_ok=True);status=case/(method+'_status.json')
        if status.exists():raise ValueError('Preserve an existing completion attempt: '+str(status))
        previous=root/('baseline_recovery10' if stage!='fresh' else 'baseline10')/identity/method
        if not connection_failure(previous):raise ValueError('No recorded outage for '+str(previous))
        old_meta=json.loads((previous/'metadata.json').read_text())
        if old_meta['episode_status']!='failed':raise ValueError('Do not regenerate a completed result')
        source=cohort/identity/'shared_observations';target=case/method;started=time.time()
        row=dict(object=identity,method=method,state='running',previous_attempt=str(previous),
            previous_attempts_included_in_cost=True,recovery_stage=stage,completed_executions_not_repeated=stage!='fresh')
        save(status,row)
        try:
            if stage=='generator':
                shutil.copytree(previous,target)
                command=[PY,ROOT/'scripts/viga_reconstruct.py','--source',source,'--output-dir',target,'--estimated-inputs','--views','12','--max-rounds','10','--resume-transport']
            elif stage=='paint':
                shutil.copytree(previous,target)
                command=[PY,ROOT/'scripts/resume_procedura_paint.py',target]
            else:
                command=[PY,ROOT/'scripts'/(method+'_reconstruct.py'),'--source',source,'--output-dir',target,'--views','12','--max-rounds','10' if method=='viga' else '4','--estimated-inputs' if method=='viga' else '--frozen-package']
                if method=='procedura' and (previous/'plan.json').exists():shutil.copytree(previous,target);command.append('--resume')
            save(case/(method+'_continuation.json'),dict(**row,original_model=old_meta['model'],round_limit=10 if method=='viga' else 4,
                source_manifest_sha256=hashlib.sha256((source/'inputs/cameras.json').read_bytes()).hexdigest(),GT_online=False))
            execution=run_case(case,method,command);meta=json.loads((target/'metadata.json').read_text())
            row.update(execution_state=execution['state'],generation_status=meta['episode_status'],geometry_exported=(target/'mesh.ply').exists(),paint_phase=meta.get('paint_phase'))
            evaluation=case/(method+'_evaluation');evaluation.mkdir()
            shutil.copy2(cohort/identity/'source_selection.json',evaluation/'source_selection.json')
            measurement=Path(json.loads((cohort/identity/'viga_preprocessing.json').read_text())['source'])
            (evaluation/'estimated_tsdf').symlink_to(measurement,target_is_directory=True);(evaluation/method).symlink_to(target,target_is_directory=True)
            from evaluate_uncalibrated_benchmark import evaluate
            score=evaluate(evaluation,method,20000);save(evaluation/'result.json',score)
            if score['status']=='evaluated':
                m=score['rigid_aligned_shape'];row.update(surface_mm=m['symmetric_distance_mm']['mean'],f2=m['fscore_at_2mm'],f5=m['fscore_at_5mm'])
            if execution['state']!='completed':raise RuntimeError('Completion stage did not finish')
            row['state']='completed'
        except Exception as exc:
            row.update(state='failed',error=type(exc).__name__+': '+str(exc))
            evidence=connection_failure(target,since_unix=started)
            if evidence:row.update(state='blocked_transport',connection_evidence=evidence,method_quality_failure=False)
        row['elapsed_s']=time.time()-started;save(status,row);print(json.dumps(row),flush=True)
        if row['state']!='completed':return


if __name__=='__main__':main()
