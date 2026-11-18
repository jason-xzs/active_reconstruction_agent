"""Complete joint edits and extend the four external tables with audited sources."""
from _bootstrap import ROOT
from project_paths import WORKSPACE
import argparse,csv,hashlib,json,os,shutil,subprocess,sys
from pathlib import Path
from assemble_progress_tables import write_csv


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--previous-tables',type=Path,required=True)
    p.add_argument('--cohort',type=Path,action='append',required=True)
    p.add_argument('--repair',type=Path,action='append',default=[])
    p.add_argument('--output',type=Path,required=True)
    a=p.parse_args();a.output.mkdir(parents=True,exist_ok=False)
    sources={};chosen={};failures=[]
    def read(path):
        sources[str(path)]=hashlib.sha256(path.read_bytes()).hexdigest()
        return json.loads(path.read_text())
    for cohort in a.cohort:
        state=read(cohort/'status.json')
        if state['state'] not in ('completed','partial_failure'):raise ValueError('Cohort has not terminated')
        for row in read(cohort/'runs.json'):
            if row['status']=='completed':chosen[row['object'],row['method']]=row
            else:failures.append(row)
    for repair in a.repair:
        data=read(repair/'result.json');name=data.get('object','drill')
        chosen[name,'ours_coverage_repair']=dict(object=name,method='ours_coverage_repair',job=str(repair),
            partition=data['candidate'],generator_model='gpt-6-sol',generation_status='completed',status='completed')
    blender=WORKSPACE/'omnisugar/software/blender-4.5.3-linux-x64/blender'
    env=dict(os.environ,LD_LIBRARY_PATH=str(WORKSPACE/'omnisugar/envs/isaac/lib')+os.pathsep+os.getenv('LD_LIBRARY_PATH',''))
    table3=list(csv.DictReader((a.previous_tables/'T3_visible_units_and_edits.csv').open()))
    table4=list(csv.DictReader((a.previous_tables/'T4_component_region_ablation.csv').open()))
    final=[]
    for row in chosen.values():
        job=Path(row['job']);partition=Path(row['partition']);review=job/'review'
        if row['method']=='ours_coverage_repair':inputs=job/'coverage_replay/unknown_workspace/group_inputs_02'
        else:inputs=job.parent/'observations'
        before=read(review/'summary.json')
        shutil.copy2(review/'summary.json',a.output/(row['object']+'_'+row['method']+'_before_joint.json'))
        cmd=[str(blender),'-b','-t','4','--python-exit-code','3','--python',str(ROOT/'scripts/blender_audit_joint_edits.py'),
            '--','--source',str(partition/'scene.blend'),'--review',str(review/'group_review.json'),'--output',str(review/'joint_edit_audit.json')]
        with (a.output/(row['object']+'_'+row['method']+'_joint.log')).open('w') as f:subprocess.run(cmd,stdout=f,stderr=subprocess.STDOUT,check=True,env=env)
        cmd=[sys.executable,str(ROOT/'scripts/evaluate_semantic_parts.py'),'--inputs',str(inputs),'--partition',str(partition),
            '--review-packet',str(job/'turntables'),'--output',str(review),'--protocol',str(ROOT/'configs/evaluation/semantic_parts_v2.json'),'--summarize-only']
        with (a.output/(row['object']+'_'+row['method']+'_summary.log')).open('w') as f:subprocess.run(cmd,stdout=f,stderr=subprocess.STDOUT,check=True,env=env)
        summary=read(review/'summary.json');read(review/'joint_edit_audit.json');read(review/'group_review.json')
        if summary['supported_required_units']!=before['supported_required_units']:raise ValueError('Joint execution changed a frozen semantic verdict')
        row.update(summary=summary);final.append(row)
        label={'viga':'VIGA','procedura':'Procedura'}.get(row['method'],'Ours')
        table3.append(dict(object=row['object'],method=label,variant='v12 '+row['method'],generator_model=row['generator_model'],
            generation_status=row['generation_status'],required_units=summary['required_semantic_units'],
            supported_units=len(summary['supported_required_units']),correct_units_with_four_edits=len(summary['correct_unit_with_four_individual_edit_probes']),
            supported_unit_ids=json.dumps(summary['supported_required_units']),human_reviewed=False,source=str(review/'summary.json'),
            scope='Historical coding baselines versus current measured-surface grouping. Common frozen inventory and judge; not matched generators or independent replication.'))
        if row['method'] in ('ours_regions','ours_sam'):
            table4.append(dict(object=row['object'],factor='region_execution',condition='explicit_regions' if row['method']=='ours_regions' else 'SAM',
                voxel_m=.001,required_units=summary['required_semantic_units'],supported_units=len(summary['supported_required_units']),
                correct_units_with_four_edits=len(summary['correct_unit_with_four_individual_edit_probes']),source=str(review/'summary.json'),
                scope='Same frozen proposal, seeds, photos, mesh, poses and named exclusions. Switch polygon regions versus SAM; one independent-context review per candidate.'))
    write_csv(a.output/'T3_visible_units_and_edits.csv',table3);write_csv(a.output/'T4_component_region_ablation.csv',table4)
    for filename in ('T1_fixed_input_quality.csv','T2_initial_to_final.csv','supplement_fusion_resolution.csv','T2_initial_final.png'):
        path=a.previous_tables/filename
        if path.exists():shutil.copy2(path,a.output/filename);sources[str(path)]=hashlib.sha256(path.read_bytes()).hexdigest()
    (a.output/'new_results.json').write_text(json.dumps(final,indent=2))
    (a.output/'retained_failures.json').write_text(json.dumps(failures,indent=2))
    (a.output/'scope.json').write_text(json.dumps(dict(manuscript_modified=False,formal_paper_ready=False,
        source_sha256=sources,T3_rows=len(table3),T4_rows=len(table4),
        scope='Three-object development evidence. Same-object corrections are not repetitions. Historical baseline generators remain disclosed. Joint geometric edit probes do not establish native procedural edit performance. Independent annotation replication is still missing.'),indent=2))


if __name__=='__main__':main()
