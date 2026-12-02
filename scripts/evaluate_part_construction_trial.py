"""Evaluate a terminated conditional part-program trial, keeping raw-cohort results separate."""
from _bootstrap import ROOT
import argparse,json,os,shutil,subprocess,sys,time,hashlib
from pathlib import Path
from evaluate_uncalibrated_benchmark import evaluate


def main():
    p=argparse.ArgumentParser();p.add_argument('--root',type=Path,required=True);p.add_argument('--trial',required=True);p.add_argument('--object',required=True)
    p.add_argument('--resume-evaluation',action='store_true',help='Complete deterministic probes from a saved review; no new model request')
    a=p.parse_args()
    root=a.root.resolve();run=root/a.trial;job=root/(a.trial+'_execution');out=root/(a.trial+'_evaluation')
    while not (job/'status.json').exists() or json.loads((job/'status.json').read_text())['state']=='running':time.sleep(10)
    out.mkdir(exist_ok=a.resume_evaluation)
    if (out/'summary.json').exists():raise ValueError('Preserve the completed trial summary')
    meta=json.loads((run/'metadata.json').read_text());summary=json.loads((run/'harness/summary.json').read_text());selected=Path(summary['latest_asset'])
    original=next(r for r in json.loads((root/'effective10.json').read_text())['objects'] if r['object']==a.object)
    original_asset=Path(json.loads((Path(original['run'])/'metadata.json').read_text())['selected_asset'])
    identical=True
    for name in ('candidate.ply','mesh.obj','components.json','partition.json'):
        first,second=original_asset/name,selected/name
        if first.exists()!=second.exists() or first.exists() and hashlib.sha256(first.read_bytes()).hexdigest()!=hashlib.sha256(second.read_bytes()).hexdigest():identical=False
    if identical:
        before={k:original[k] for k in ('surface_mm','f2','f5','required_units','supported_units','editable_units')}
        row=dict(object=a.object,trial=a.trial,source_only_conditional_development=True,raw_cohort_replaced=False,
            generation_status=meta['episode_status'],retained_constructed_parts=(selected/'construction.json').exists(),
            retained_output_identical_to_original=True,before=before,after=before,
            fixed_review_reused=True,additional_judge_calls=0,same_frozen_inventory=True,human_reviewed=False)
        (out/'summary.json').write_text(json.dumps(row,indent=2));print(json.dumps(row));return
    part=out/'partition'
    if a.resume_evaluation:
        if (out/'estimated_tsdf').resolve()!=selected.resolve() or (out/'codex').resolve()!=run.resolve():raise ValueError('Trial selected asset changed')
        for name in ('scene.blend','mesh.obj','components.json'):
            if hashlib.sha256((selected/name).read_bytes()).digest()!=hashlib.sha256((part/name).read_bytes()).digest():raise ValueError('Saved review does not match selected asset')
        if hashlib.sha256((out/'source_selection.json').read_bytes()).digest()!=hashlib.sha256((root/'development10'/a.object/'source_selection.json').read_bytes()).digest():raise ValueError('Evaluation source changed')
    else:
        shutil.copy2(root/'development10'/a.object/'source_selection.json',out/'source_selection.json')
        (out/'estimated_tsdf').symlink_to(selected,target_is_directory=True);(out/'codex').symlink_to(run,target_is_directory=True)
        part.mkdir()
        for name in ('scene.blend','mesh.obj','components.json'):shutil.copy2(selected/name,part/name)
        if (selected/'partition.json').exists():shutil.copy2(selected/'partition.json',part/'partition.json')
        else:
            components=json.loads((selected/'components.json').read_text())
            (part/'partition.json').write_text(json.dumps(dict(parts=[dict(name=c['name'],description=c['name']) for c in components],GT_read=False,grouping_changed=False,source=str(selected)),indent=2))
    result=evaluate(out,'codex',20000);m=result['rigid_aligned_shape']
    semantic=root/'semantic10'/a.object;review=out/'semantic_review'
    env=dict(os.environ,LD_LIBRARY_PATH='/share/personal/xiangzishang/omnisugar/envs/isaac/lib')
    if a.resume_evaluation:
        from complete_semantic_edit_probes import complete
        complete(part,review/'review/summary.json')
    else:
        with (out/'review.log').open('w') as log:subprocess.run([sys.executable,str(ROOT/'scripts/review_frozen_parts.py'),
            '--partition',str(part),'--inputs',str(semantic/'source_photos'),'--inventory',str(semantic/'inventory'),
            '--generation-job',str(job),'--output',str(review)],stdout=log,stderr=log,env=env,check=True)
    score=json.loads((review/'review/summary.json').read_text())
    row=dict(object=a.object,trial=a.trial,source_only_conditional_development=True,raw_cohort_replaced=False,
        generation_status=meta['episode_status'],retained_constructed_parts=(selected/'construction.json').exists(),
        before={k:original[k] for k in ('surface_mm','f2','f5','required_units','supported_units','editable_units')},
        after=dict(surface_mm=m['symmetric_distance_mm']['mean'],f2=m['fscore_at_2mm'],f5=m['fscore_at_5mm'],
            required_units=score['required_semantic_units'],supported_units=len(score['supported_required_units']),editable_units=len(score['correct_unit_with_four_individual_edit_probes'])),
        same_frozen_inventory=True,GT_only_after_generation=True,human_reviewed=False,
        deterministic_evaluation_resumed=a.resume_evaluation,additional_model_calls_for_resume=0 if a.resume_evaluation else None)
    (out/'summary.json').write_text(json.dumps(row,indent=2));print(json.dumps(row))


if __name__=='__main__':main()
