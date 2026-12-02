"""Review completed outputs against frozen inventories; never feed scores to generation."""
from _bootstrap import ROOT
import argparse,json,os,shutil,subprocess,sys,time,hashlib
from pathlib import Path
from evaluate_frozen_visual_judge import prepare,judge,existing_judgments
from run_development_cohort import save
from runtime.baseline_sources import baseline_case


def state(path):
    if not path.exists():return None
    return json.loads(path.read_text()).get('state')


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--root',type=Path,required=True)
    p.add_argument('--kind',choices=['visual','parts'],required=True)
    p.add_argument('--output',type=Path)
    p.add_argument('--reuse-output',type=Path)
    p.add_argument('--wait-job',type=Path)
    p.add_argument('--objects',nargs='+')
    p.add_argument('--publish-completed',action='store_true',help='Publish new successful review pointers; preserve previous per-case status in this attempt')
    a=p.parse_args();root=a.root.resolve();out=a.output.resolve() if a.output else root/(a.kind+'_recovery10');out.mkdir(exist_ok=True)
    objects=json.loads((root/'development10/cohort.json').read_text())['objects']
    if a.objects:
        if not set(a.objects)<={x['id'] for x in objects}:raise ValueError('Undeclared development object')
        objects=[x for x in objects if x['id'] in a.objects]
    reuse_cache=existing_judgments(a.reuse_output) if a.kind=='visual' and a.reuse_output else {}
    effective={r['object']:r for r in json.loads((root/'effective10.json').read_text())['objects']}
    baseline_inputs=root.parent/'uncalibrated_loop_v17/development10'
    sources=root.parent/'uncalibrated_loop_v7/sources'
    for item in objects:
        identity=item['id']
        for path in [baseline_inputs/identity/'shared_observations/inputs/cameras.json',root/'semantic10'/identity/'inventory/photo_inventory.json']:
            if not path.is_file():raise ValueError('Missing external evaluation evidence: '+str(path))
    for name in ['p3d_render_blender.py','p3d_p3dbench_metrics_judge.py']:
        if not (sources/name).is_file():raise ValueError('Missing pinned upstream evaluation source')
    env=dict(os.environ,LD_LIBRARY_PATH='/share/personal/xiangzishang/omnisugar/envs/isaac/lib')
    terminal={'completed','failed','blocked_transport','interrupted','stopped'}
    if a.wait_job:
        while state(a.wait_job/'status.json') not in terminal:time.sleep(10)
    required=[(r['id'],m) for r in objects for m in (['all'] if a.kind=='visual' else ['viga','procedura'])]
    rows={}
    def run(script,log,*args):
        with log.open('w') as f:subprocess.run([sys.executable,str(ROOT/'scripts'/script),*map(str,args)],stdout=f,stderr=f,env=env,check=True)
    while len(rows)<len(required):
        progressed=False
        for identity,method in required:
            key=identity+':'+method
            case=out/identity/method;status=case/'status.json'
            if key in rows:
                # A separately recorded review continuation can replace only
                # the per-case status. Refresh it before the aggregate is saved.
                rows[key]=json.loads(status.read_text());continue
            if state(status) in terminal:
                rows[key]=json.loads(status.read_text());continue
            sources_by_method={m:baseline_case(root,identity,m) for m in ('viga','procedura')}
            methods=['viga','procedura'] if method=='all' else [method]
            gate=[m for m in methods if state(sources_by_method[m]/(m+'_status.json')) not in terminal]
            if gate:
                continue  # Wait for actual generation status, not a transient batch gate.
            case.mkdir(parents=True,exist_ok=True);row=dict(object=identity,method=method,state='running');save(status,row)
            try:
                if method=='all':
                    benchmark=case/'benchmark';target=benchmark/identity;target.mkdir(parents=True,exist_ok=True)
                    shutil.copy2(root/'development10'/identity/'source_selection.json',target/'source_selection.json')
                    target=target/'offline_evaluation';target.mkdir(exist_ok=True)
                    ours=Path(effective[identity]['run']).parent/'evaluation/offline_evaluation/codex_aligned.ply'
                    candidates={'codex':ours,**{m:sources_by_method[m]/(m+'_evaluation/offline_evaluation')/(m+'_aligned.ply') for m in methods}}
                    present=[]
                    for m,mesh in candidates.items():
                        if mesh.is_file():
                            link=target/(m+'_aligned.ply')
                            if not link.exists():link.symlink_to(mesh)
                            present.append(m)
                    if not present:raise ValueError('No frozen prediction')
                    packet=case/'review';packet.mkdir(exist_ok=True)
                    manifest=prepare(benchmark,packet,sources,[identity],present)
                    judge(manifest,packet,sources,reuse_cache=reuse_cache)
                    row.update(methods=present,missing_methods=sorted(set(candidates)-set(present)),results=json.loads((packet/'results.json').read_text()))
                else:
                    source=sources_by_method[method]
                    meta=source/method/'metadata.json'
                    if not meta.exists() or not (source/method/'mesh.ply').exists():raise ValueError('No frozen exported asset')
                    part=case/'partition';semantic=root/'semantic10'/identity
                    package=baseline_inputs/identity/'shared_observations/inputs'
                    reused_score=None
                    if a.reuse_output:
                        previous=a.reuse_output.resolve()/identity/method;old_part=previous/'partition'
                        manifest=old_part/'partition.json';native=source/method/('scene.blend' if method=='viga' else 'final.scad')
                        if manifest.exists() and json.loads(manifest.read_text()).get('source_sha256')==hashlib.sha256(native.read_bytes()).hexdigest() and (old_part/'edit_audit.json').exists():
                            part=old_part
                            candidate=previous/'review/review/summary.json'
                            if identity=='ycb_006_mustard_bottle' and method=='viga':candidate=root/'viga_bottle_review_retry/review/summary.json'
                            if candidate.exists():reused_score=candidate
                    if not (part/'partition.json').exists():run('prepare_authored_part_diagnostic.py',case/'prepare.log',
                        '--source',source/method,'--kind',method,'--inputs',package,'--output',part,'--no-photo-packet')
                    review=case/'review'
                    if reused_score is None and not (review/'review/summary.json').exists():run('review_frozen_parts.py',case/'review.log',
                        '--partition',part,'--inputs',semantic/'source_photos','--inventory',semantic/'inventory',
                        '--generation-job',source/(method+'_execution'),'--output',review)
                    from complete_semantic_edit_probes import complete
                    score_path=reused_score or review/'review/summary.json';score=complete(part,score_path)
                    row.update(required_units=score['required_semantic_units'],supported_units=len(score['supported_required_units']),
                        editable_units=len(score['correct_unit_with_four_individual_edit_probes']),score=str(score_path),reused_review=reused_score is not None,
                        source_mesh_sha256=hashlib.sha256((source/method/'mesh.ply').read_bytes()).hexdigest(),
                        scope='Existing authored groups with identical Blender edit probes; not native code-edit performance')
                row['state']='completed'
            except Exception as e:row.update(state='failed',error=f'{type(e).__name__}: {e}')
            save(status,row);rows[key]=row;progressed=True
            if a.publish_completed and row['state']=='completed':
                previous=root/(a.kind+'_completed10')/identity/method/'status.json'
                if previous.exists():shutil.copy2(previous,case/'previous_status.json')
                save(previous,row)
            save(out/'status.json',dict(state='running',objects=list(rows.values()),total=len(required)))
            print(json.dumps({k:v for k,v in row.items() if k!='results'}),flush=True)
        if len(rows)<len(required) and not progressed:time.sleep(10)
    save(out/'status.json',dict(state='completed',objects=list(rows.values()),total=len(required),
        GT_only_after_generation=True,frozen_source_inventories=True,human_reviewed=False))
    if a.publish_completed:
        published=root/(a.kind+'_completed10')
        records=[json.loads(p.read_text()) for p in sorted(published.glob('*/*/status.json'))]
        save(published/'status.json',dict(state='completed',objects=records,total=10 if a.kind=='visual' else 20,
            GT_only_after_generation=True,frozen_source_inventories=True,human_reviewed=False,continuation=str(out)))


if __name__=='__main__':main()
