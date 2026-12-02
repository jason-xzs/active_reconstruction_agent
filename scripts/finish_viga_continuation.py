"""Complete only the remaining original VIGA calls, then evaluate the frozen export."""
from _bootstrap import ROOT
import argparse,json,shutil,time
from pathlib import Path
from run_development_cohort import PY,run_case,save
from runtime.transport_failure import connection_failure


def main():
    p=argparse.ArgumentParser();p.add_argument('--root',type=Path,required=True);p.add_argument('--case',type=Path,required=True)
    p.add_argument('--benchmark',type=Path,required=True);p.add_argument('--object',required=True);a=p.parse_args()
    root=a.root.resolve();case=a.case.resolve();source=a.benchmark/a.object;started=time.time()
    row=dict(object=a.object,method='viga',state='running',continuation=str(case/'continuation_source.json'))
    save(case/'viga_status.json',row)
    overrides=json.loads((root/'baseline_overrides.json').read_text()) if (root/'baseline_overrides.json').exists() else {}
    overrides[a.object+':viga']=str(case);save(root/'baseline_overrides.json',overrides)
    try:
        execution=run_case(case,'viga',[PY,ROOT/'scripts/viga_reconstruct.py','--source',source/'shared_observations',
            '--output-dir',case/'viga','--estimated-inputs','--views','12','--max-rounds','10','--resume-transport'])
        meta=json.loads((case/'viga/metadata.json').read_text())
        row.update(generation_status=meta['episode_status'],geometry_exported=(case/'viga/mesh.ply').exists())
        evaluation=case/'viga_evaluation';evaluation.mkdir()
        shutil.copy2(source/'source_selection.json',evaluation/'source_selection.json')
        reference=Path(json.loads((source/'viga_preprocessing.json').read_text())['source'])
        (evaluation/'estimated_tsdf').symlink_to(reference,target_is_directory=True)
        (evaluation/'viga').symlink_to(case/'viga',target_is_directory=True)
        from evaluate_uncalibrated_benchmark import evaluate
        score=evaluate(evaluation,'viga',20000);save(evaluation/'result.json',score)
        if score['status']=='evaluated':
            metric=score['rigid_aligned_shape'];row.update(surface_mm=metric['symmetric_distance_mm']['mean'],f2=metric['fscore_at_2mm'],f5=metric['fscore_at_5mm'])
        if execution['state']!='completed':raise ValueError('Continuation did not complete; retain partial output')
        row['state']='completed'
    except Exception as error:
        row.update(state='failed',error=type(error).__name__+': '+str(error))
        evidence=connection_failure(case/'viga',since_unix=started)
        if evidence:row.update(state='blocked_transport',connection_evidence=evidence)
    row['elapsed_s']=time.time()-started;save(case/'viga_status.json',row)


if __name__=='__main__':main()
