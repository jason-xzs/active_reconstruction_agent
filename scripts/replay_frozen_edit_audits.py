"""Re-execute corrected geometric edits for a predeclared frozen cohort; no model calls."""
from _bootstrap import ROOT
import argparse,concurrent.futures,hashlib,json,os,subprocess,time
from pathlib import Path
from harness.uncalibrated_workspace import BLENDER
from runtime.part_review_sources import complete_orientation_reviews
from evaluate_semantic_parts import summarize_targets
from run_development_cohort import save


def digest(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()


def declare(root):
    older=root.parent/'uncalibrated_loop_v20';corrected=complete_orientation_reviews(older)
    tasks=[]
    for t in json.loads((older/'orientation_review_protocol.json').read_text())['tasks']:
        tasks.append(dict(id=t['id'],object=t['object'],method=t['method'],partition=t['partition'],score=corrected[t['id']]['score']))
    for folder,identities,method in [(older/'raw_v23_semantic',['ycb_051_large_clamp','ycb_037_scissors'],'ours_v23'),
        (root/'program_semantic3_continued',['ycb_025_mug','ycb_051_large_clamp','ycb_037_scissors'],'program')]:
        for identity in identities:
            review=folder/identity/'ours_review';manifest=json.loads((review/'manifest.json').read_text())
            tasks.append(dict(id=identity+'__'+method,object=identity,method=method,
                partition=manifest['source_partition'],score=str(review/'review/summary.json')))
    for t in tasks:
        t.update(source_scene_sha256=digest(Path(t['partition'])/'scene.blend'),
            source_mesh_sha256=digest(Path(t['partition'])/'mesh.obj'),old_score_sha256=digest(t['score']))
    return tasks


def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--root',type=Path,required=True)
    p.add_argument('--output',type=Path,required=True);p.add_argument('--workers',type=int,default=4);a=p.parse_args()
    root=a.root.resolve();out=a.output.resolve();out.mkdir(parents=True,exist_ok=False);tasks=declare(root)
    save(out/'protocol.json',dict(tasks=tasks,total=len(tasks),model_requests=0,
        operation='World-axis +10% size transform after geometry modifiers, without removing/baking modifiers',
        same_tolerance=True,same_unchanged_assets=True,same_frozen_model_verdicts=True,
        old_scores_preserved=True,adoption='Only after every declared audit completes; no selective adoption'))
    env=dict(os.environ,LD_LIBRARY_PATH='/share/personal/xiangzishang/omnisugar/envs/isaac/lib')
    def execute(task):
        case=out/task['id'];case.mkdir();started=time.monotonic();row={**task,'state':'running'};save(case/'status.json',row)
        try:
            partition=Path(task['partition']);score=Path(task['score']);review=score.parent
            old=json.loads(score.read_text());verdict=json.loads((review/'group_review.json').read_text())
            def run(script,target,*extra):
                with (case/(script+'.log')).open('w') as log:
                    subprocess.run([BLENDER,'--background','--factory-startup','--threads','2','--python-exit-code','1',
                        '--python',str(ROOT/'scripts'/script),'--','--source',str(partition/'scene.blend'),
                        '--output',str(target),*map(str,extra)],env=env,stdout=log,stderr=log,check=True)
            run('blender_audit_part_edits.py',case/'edit_audit.json')
            audit=json.loads((case/'edit_audit.json').read_text())
            if any(len(set(r['predicted_groups']))>1 for r in verdict['targets']):
                run('blender_audit_joint_edits.py',case/'joint_edit_audit.json','--review',review/'group_review.json')
                audit['joint_results']=json.loads((case/'joint_edit_audit.json').read_text())['joint_results']
            result=summarize_targets(json.loads((review/'photo_inventory.json').read_text()),verdict,audit)
            if set(result['supported_required_units'])!=set(old['supported_required_units']):raise ValueError('Semantic verdict changed in a geometric-only replay')
            if digest(score)!=task['old_score_sha256'] or digest(partition/'scene.blend')!=task['source_scene_sha256'] or digest(partition/'mesh.obj')!=task['source_mesh_sha256']:
                raise ValueError('Frozen source changed during deterministic replay')
            updated={**old,**result,'dimension_operation':audit['dimension_operation'],'additional_model_requests':0}
            save(case/'summary.json',updated)
            row.update(state='completed',required=result['required_semantic_units'],supported=len(result['supported_required_units']),
                before_editable=len(old['correct_unit_with_four_individual_edit_probes']),
                after_editable=len(result['correct_unit_with_four_individual_edit_probes']),new_score=str(case/'summary.json'))
        except Exception as exc:row.update(state='failed',error=type(exc).__name__+': '+str(exc))
        row['elapsed_s']=time.monotonic()-started;save(case/'status.json',row);return row
    rows=[];save(out/'status.json',dict(state='running',objects=rows,total=len(tasks)))
    with concurrent.futures.ThreadPoolExecutor(max_workers=a.workers) as pool:
        futures=[pool.submit(execute,t) for t in tasks]
        for future in concurrent.futures.as_completed(futures):
            row=future.result();rows.append(row)
            save(out/'status.json',dict(state='running',objects=rows,total=len(tasks)))
            print(json.dumps({k:row[k] for k in ('id','state','before_editable','after_editable','error') if k in row}),flush=True)
    save(out/'status.json',dict(state='completed' if all(r['state']=='completed' for r in rows) else 'partial_failure',
        objects=rows,total=len(tasks),model_requests=0,old_scores_unchanged=True))


if __name__=='__main__':main()
