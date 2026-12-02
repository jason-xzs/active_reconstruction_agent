"""Two-object development repair from frozen groups; never replace raw-run results."""
from _bootstrap import ROOT
import argparse,json,os,shutil,subprocess,sys,time
from pathlib import Path
from run_development_cohort import save


def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--protocol',type=Path,required=True)
    p.add_argument('--object',required=True);p.add_argument('--output',type=Path,required=True)
    p.add_argument('--resume-evaluation',action='store_true',help='Evaluate a frozen completed generation without invoking its model again');a=p.parse_args()
    protocol=json.loads(a.protocol.read_text());item=next(r for r in protocol['objects'] if r['id']==a.object)
    out=a.output.resolve();out.mkdir(parents=True,exist_ok=a.resume_evaluation);run=out/'repair';job=out/'generation_execution'
    if a.resume_evaluation:
        if json.loads((job/'status.json').read_text())['state']=='running' or not json.loads((job/'process_terminal.json').read_text()).get('process_wait_completed'):
            raise ValueError('Generation must be terminated before evaluation')
        shutil.copy2(out/'status.json',out/'evaluation_failure_status.json')
    else:save(out/'status.json',dict(state='running',object=a.object,stage='generation',formal_test=False))
    command=[sys.executable,str(ROOT/'scripts/run_frozen_job.py'),'--job',str(job),
        '--perception-device',os.getenv('PERCEPTION_DEVICE','cuda:2'),'--',sys.executable,
        str(ROOT/'scripts/codex_fixed_reconstruct.py'),'--asset',item['asset'],'--inputs',item['inputs'],
        '--output',str(run),'--focus','components']
    if not a.resume_evaluation:
        with (out/'generation.log').open('w') as f:result=subprocess.run(command,stdout=f,stderr=f)
    meta=run/'metadata.json';summary=run/'harness/summary.json'
    if not meta.exists() or not summary.exists():
        save(out/'status.json',dict(state='failed',stage='generation',exit_code=result.returncode if not a.resume_evaluation else None));raise SystemExit(1)
    selected=Path(json.loads(summary.read_text())['latest_asset'])
    row=dict(state='running',object=a.object,selected_asset=str(selected),stage='frozen_evaluation',
        generation=json.loads(meta.read_text())['episode_status'],formal_test=False,GT_online=False,
        raw_results_replaced=False,human_reviewed=False,variants={});save(out/'status.json',row)
    from evaluate_uncalibrated_benchmark import evaluate
    from complete_semantic_edit_probes import complete
    release=Path(protocol['evaluation_release']);semantic=release/'semantic10'/a.object
    env=dict(os.environ,LD_LIBRARY_PATH='/share/personal/xiangzishang/omnisugar/envs/isaac/lib')
    try:
        evaluation_root=out/('evaluation_continued' if a.resume_evaluation else 'evaluation');evaluation_root.mkdir()
        for variant,asset in [('before',Path(item['asset'])),('after',selected)]:
            case=evaluation_root/variant;case.mkdir();part=case/'partition';part.mkdir()
            shutil.copy2(release/'development10'/a.object/'source_selection.json',case/'source_selection.json')
            (case/'estimated_tsdf').symlink_to(asset,target_is_directory=True)
            target=case/'codex';target.mkdir();(target/'mesh.ply').symlink_to(asset/'candidate.ply')
            for name in ('scene.blend','mesh.obj','components.json'):shutil.copy2(asset/name,part/name)
            if (asset/'partition.json').exists():shutil.copy2(asset/'partition.json',part/'partition.json')
            else:save(part/'partition.json',dict(parts=[dict(name=r['name']) for r in json.loads((part/'components.json').read_text())],GT_read=False))
            # This entry evaluates the frozen candidate surface directly. A
            # synthetic Codex metadata file must not stand in for termination.
            result=evaluate(case,'estimated_tsdf',20000);m=result['rigid_aligned_shape']
            review=case/'semantic_review'
            with (case/'review.log').open('w') as f:subprocess.run([sys.executable,str(ROOT/'scripts/review_frozen_parts.py'),
                '--partition',str(part),'--inputs',str(semantic/'source_photos'),'--inventory',str(semantic/'inventory'),
                '--generation-job',str(job),'--output',str(review)],stdout=f,stderr=f,env=env,check=True)
            score=complete(part,review/'review/summary.json')
            row['variants'][variant]=dict(surface_mm=m['symmetric_distance_mm']['mean'],f2=m['fscore_at_2mm'],
                required=score['required_semantic_units'],supported=len(score['supported_required_units']),
                editable=len(score['correct_unit_with_four_individual_edit_probes']))
            save(out/'status.json',row)
        row.update(state='completed',stage='completed',scope='Conditional development repair, not a full raw-observation run or a causal ablation.')
    except Exception as error:row.update(state='failed',error=type(error).__name__+': '+str(error))
    save(out/'status.json',row);print(json.dumps(row))
    if row['state']=='failed':raise SystemExit(1)


if __name__=='__main__':main()
