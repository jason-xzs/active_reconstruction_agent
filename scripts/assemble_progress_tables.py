"""Four reviewable development tables with source/version status, outside paper."""
from _bootstrap import ROOT
import argparse,csv,hashlib,json,shutil
from pathlib import Path


def read(path):return json.loads(Path(path).read_text())
def digest(path):return hashlib.sha256(Path(path).read_bytes()).hexdigest()
def write_csv(path,rows):
    if not rows:return
    fields=list(dict.fromkeys(k for row in rows for k in row))
    with path.open('w') as f:
        writer=csv.DictWriter(f,fieldnames=fields);writer.writeheader();writer.writerows(rows)


def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--project',type=Path,required=True)
    p.add_argument('--run',type=Path,required=True);a=p.parse_args();r=a.run.resolve();project=a.project.resolve()
    out=r/'table_drafts';out.mkdir(exist_ok=True);sources={}
    def sourced(path):
        path=Path(path);sources[str(path)]=digest(path);return read(path)
    rows=sourced(r/'fixed_table_job/results/results.json')['rows']
    visual_root=project/'experiments/uncalibrated_loop_v7/frozen_visual_judge'
    visual=sourced(visual_root/'results.json');manifest=sourced(visual_root/'manifest.json')
    mapping={'DA3 + TSDF':'raw_tsdf','DA3 + overlap refinement':'estimated_tsdf','VIGA':'viga','Procedura':'procedura','Ours':'codex'}
    for row in rows:
        method=mapping[row['method']];score=next(x for x in visual if (x['object'],x['method'])==(row['object'],method))
        entry=next(x for x in manifest if (x['object'],x['method'])==(row['object'],method))
        if digest(entry['mesh'])!=score['mesh_sha256']:raise ValueError('Visual review no longer matches its frozen geometry')
        cache=read(project/'experiments/uncalibrated_benchmark_v2'/row['object']/'offline_evaluation'/(method+'.json'))
        if any(digest(p)!=h for p,h in cache['input_sha256'].items()):raise ValueError('Original geometry source changed')
        row.update(visual_geometry_1_10=score['scores_1_10']['geometry'],visual_semantic_1_10=score['scores_1_10']['semantic'],
            visual_aesthetics_1_10=score['scores_1_10']['aesthetics'],size_error_xyz_mm=json.dumps(score['size_error_xyz_mm']),
            visual_protocol='Frozen v7 P3D clay rubric, GPT-6-sol medium, one blind review; original mesh and render hashes verified')
    for name in ('drill','clamp','assembly11'):
        native=r/f'native_evaluation_{name}/result.json'
        if native.exists():rows.append(sourced(native))
        colmap=project/'experiments/uncalibrated_loop_v9/colmap'/name/'metadata.json'
        if colmap.exists():
            d=sourced(colmap)
            if d.get('episode_status')!='failed':raise ValueError('Unexpected COLMAP status; evaluate exported geometry explicitly')
            rows.append(dict(object=name,method='COLMAP',variant='native_unknown_pose_v9',source_asset=str(colmap.parent),
                model='SIFT/SfM/PatchMatch',generation_status='failed_'+d['failure']['stage'],
                adaptation='Native unknown poses; depth used for metric scale/range only',failure_detail=d['failure']['detail']))
    write_csv(out/'T1_fixed_input_quality.csv',rows)
    progress=[]
    for name in ('drill','clamp','mug','cube'):
        path=r/f'initial_final_{name}/results/results.json'
        if not path.exists():continue
        data=sourced(path)
        manifest=sourced(Path(data['episode'])/'source_manifest.json')
        provenance=dict(episode=data['episode'],model=manifest.get('model'),
            session_strategy=manifest.get('session_strategy','historical_fresh'),
            workflow_version=(manifest.get('harness_workflow_release') or {}).get('version','historical_before_versioned_workflows'),
            cost_scope='Whole episode, repeated on both stages; do not sum the paired rows')
        for row in data['rows']:progress.append(dict(object=name,episode_state=data['episode_state'],**provenance,**row,**data['cost']))
    write_csv(out/'T2_initial_to_final.csv',progress)
    component=[]
    old_proposal_model=read(project/'experiments/uncalibrated_loop_v4/assembly_native_parts/input_manifest.json')['model']
    comparisons=[('Ours','v9 reuse of v4 SAM proposal',old_proposal_model,project/'experiments/uncalibrated_loop_v9/semantic_units_comparison/ours/summary.json'),
        ('Ours','v11 explicit regions, 1mm','gpt-6-sol',r/'assembly_semantic_review/summary.json'),
        ('Ours','v11 same regions, 0.5mm candidate','gpt-6-sol',r/'fine_semantic_review/summary.json'),
        ('Ours','v11 explicit named exclusions, 0.5mm candidate','gpt-6-sol',r/'ownership_semantic_review/summary.json'),
        ('VIGA','frozen local integration','gpt-5.6-sol',project/'experiments/uncalibrated_loop_v9/semantic_units_comparison/viga/summary.json'),
        ('Procedura','frozen local integration','gpt-5.6-sol',project/'experiments/uncalibrated_loop_v9/semantic_units_comparison/procedura/summary.json')]
    for name,variant,model,path in comparisons:
        if not path.exists():continue
        data=sourced(path)
        component.append(dict(object='assembly11',method=name,variant=variant,generator_model=model,
            required_units=data['required_semantic_units'],supported_units=len(data['supported_required_units']),
            correct_units_with_four_edits=len(data['correct_unit_with_four_individual_edit_probes']),
            supported_unit_ids=json.dumps(data['supported_required_units']),human_reviewed=data['human_reviewed'],source=str(path)))
    write_csv(out/'T3_visible_units_and_edits.csv',component)
    ablations=[]
    conditions=[('region_execution','SAM',.001,r/'sam_semantic_review/summary.json'),
        ('region_execution','explicit_regions',.001,r/'assembly_semantic_review/summary.json'),
        ('fusion_resolution','1mm',.001,r/'assembly_semantic_review/summary.json'),
        ('fusion_resolution','0.5mm',.0005,r/'fine_semantic_review/summary.json'),
        ('named_ownership_exclusions','off',.0005,r/'fine_semantic_review/summary.json'),
        ('named_ownership_exclusions','on',.0005,r/'ownership_semantic_review/summary.json')]
    for factor,condition,voxel,path in conditions:
        if not path.exists():continue
        d=sourced(path);ablations.append(dict(object='assembly11',factor=factor,condition=condition,voxel_m=voxel,
            required_units=d['required_semantic_units'],supported_units=len(d['supported_required_units']),
            correct_units_with_four_edits=len(d['correct_unit_with_four_individual_edit_probes']),
            scope='Conditional one-factor development comparison. Same photos and estimated poses; only named factor changes. Each unique candidate has one model review; reused results are not independent repetitions.',
            source=str(path)))
    write_csv(out/'T4_component_region_ablation.csv',ablations)
    sensitivity=r/'fusion_evaluation_v2/results/table.csv'
    if sensitivity.exists():shutil.copy2(sensitivity,out/'supplement_fusion_resolution.csv');sources[str(sensitivity)]=digest(sensitivity)
    scope=dict(manuscript_modified=False,formal_paper_ready=False,
        T1='15 frozen historical outputs re-evaluated at 20k samples, plus available native BundleSDF attempts. Existing clay/size scores reused only for verified historical assets. Native visual scores remain unmeasured. Coding generators here are GPT-5.6-sol, not current GPT-6-sol mainline. Incomplete exports retain their status.',
        T2='First original saved RGB-D replay versus actual retained final asset. Full reference surface coverage, rigid-only evaluation. Costs are whole episodes. Incomplete and interrupted runs stay labeled.',
        T3='One development assembly, common final-mesh edit probes and one independent-context model review. Versions and generator models differ; not a final current-model ranking or native editing workflow comparison.',
        T4='Single-object conditional frozen-proposal ablation. Not a multi-object policy trial with tool availability changed. Fusion-resolution factorial is supplementary.',
        input_sha256=sources)
    (out/'scope.json').write_text(json.dumps(scope,indent=2));print(json.dumps(dict(T1=len(rows),T2=len(progress),T3=len(component),T4=len(ablations))),flush=True)


if __name__=='__main__':main()
