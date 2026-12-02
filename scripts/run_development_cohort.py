"""Fixed ten-object development cohort, with explicit failures and sensor-only inputs.

This is a static virtual-camera modeling diagnostic, not an embodied-policy test.
VIGA shares the in-run measured mask/pose/scale package; that preprocessing is
reported separately and must be counted for any end-to-end cost comparison.
"""
from _bootstrap import ROOT
import argparse
from datetime import datetime, timezone
import hashlib
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import time

PY=Path('/share/personal/xiangzishang/omnisugar/envs/viga/bin/python')
ISAAC=PY.parents[2]/'isaac/bin/python'


def save(path,value):
    path.parent.mkdir(parents=True,exist_ok=True)
    temporary=path.with_suffix(path.suffix+f'.{os.getpid()}.tmp')
    temporary.write_text(json.dumps(value,indent=2));temporary.replace(path)


def select(root):
    manifest=root/'cohort.json'
    if manifest.exists():raise ValueError('Cohort already frozen')
    old=json.loads((ROOT/'experiments/uncalibrated_loop_v16/asset_library/inventory.json').read_text())
    ids=['ycb_035_power_drill','ycb_051_large_clamp','fusion_53461_a5942665',
        'ycb_025_mug','ycb_024_bowl','ycb_006_mustard_bottle','ycb_037_scissors',
        'fusion_53438_cbae3473','fusion_53589_3ddda1f8','fusion_53728_43e862fe']
    rows=[]
    for identity in ids:
        row=next(r for r in old['objects'] if r['identity']==identity)
        rows.append(dict(id=identity,asset_json=row['asset_json'],mesh_sha256=row['mesh_sha256'],
            source=row['source'],role='development',previously_exposed_or_not_audited=True))
    save(manifest,dict(objects=rows,created_utc=datetime.now(timezone.utc).isoformat(),
        selection='Six varied everyday objects and four structured assemblies from the previously imported development pool; no new held-out object used.',
        capture=dict(azimuths=6,elevations_deg=[25,60],view_count=12,width=1024,height=1024,radius_m=.30),
        method=dict(model='gpt-6-sol',reasoning_effort='medium',authentication='chatgpt',max_asset_versions=6),
        metrics=['surface distance mm','F@2mm','F@5mm','surface coverage','export/part-construction status','wall time','reported tokens'],
        failure_policy='Retain every object; no output has F-score zero. Distance is undefined without mesh and reported with evaluated/total counts. Never average only successful F-scores.',
        no_overall_quality_success_threshold=True,development_not_final_test=True,
        online_inputs='Raw RGB, metric depth and factory intrinsics only; no masks, poses, CAD or part inventory supplied to Ours.',
        viga_scope='Local current-account VIGA, three feedback rounds, same images with shared Ours-measured masks and estimated pose/scale; preprocessing dependency and cost reported.',
        robot_acquisition=False))


def wait_status(path,producer):
    while not path.exists():
        if producer.exists() and json.loads(producer.read_text())['state'] in ('completed','failed'):
            return dict(state='failed',error='Producer terminated without this object status')
        time.sleep(5)
    while True:
        data=json.loads(path.read_text())
        if data['state'] not in ('pending','running'):return data
        time.sleep(5)


def run_case(case,stage,command,device='cuda:2'):
    job=case/(stage+'_execution')
    if job.exists():
        state=json.loads((job/'status.json').read_text())
        while state['state'] in ('pending','running'):
            time.sleep(5);state=json.loads((job/'status.json').read_text())
        return state
    case.mkdir(parents=True,exist_ok=True)
    launcher=ROOT/'scripts/run_frozen_job.py'
    env=dict(os.environ,LD_LIBRARY_PATH='/share/personal/xiangzishang/omnisugar/envs/isaac/lib')
    with (case/(stage+'_launch.log')).open('w') as stream:
        subprocess.run([str(PY),str(launcher),'--job',str(job),'--perception-device',device,'--',*map(str,command)],stdout=stream,stderr=subprocess.STDOUT,env=env)
    return json.loads((job/'status.json').read_text())


def sensor_package(case):
    capture=case/'capture';source=[json.loads(s) for s in (capture/'observations.jsonl').read_text().splitlines()]
    output=case/'sensor_inputs';output.mkdir(exist_ok=False);records=[];hashes=[]
    for i,row in enumerate(source):
        record=dict(id=i,intrinsics=row['intrinsics'],intrinsics_source='factory_sensor_metadata')
        proof=dict(id=i)
        for key,suffix in [('rgb','.png'),('depth_npy','.npy')]:
            target=output/(f'{i:02d}'+suffix);shutil.copy2(row[key],target)
            record[key]=str(target);proof[key+'_sha256']=hashlib.sha256(target.read_bytes()).hexdigest()
        records.append(record);hashes.append(proof)
    if len(records)!=12:raise ValueError('Incomplete declared capture')
    save(output/'inputs.json',dict(camera_extrinsics='unknown',records=records))
    save(case/'input_identity.json',dict(records=hashes,masks_supplied=False,poses_supplied=False,GT_supplied=False))
    save(case/'source_selection.json',dict(source=str(capture),selected_record_indices=list(range(len(source))),
        evaluator_only=True,legacy_pose_fields_excluded=True,legacy_masks_excluded=True))


def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('stage',choices=['select','capture','ours','viga','colmap','evaluate'])
    p.add_argument('--root',type=Path,required=True)
    p.add_argument('--shard-index',type=int,default=0);p.add_argument('--shard-count',type=int,default=1)
    p.add_argument('--perception-device',default='cuda:2')
    a=p.parse_args();root=a.root.resolve()
    if not 0<=a.shard_index<a.shard_count:raise ValueError('Invalid batch shard')
    if a.shard_count>1 and a.stage not in ('ours','viga'):raise ValueError('Only modeling supports multiple dispatch workers')
    if a.stage=='select':select(root);return
    cohort=json.loads((root/'cohort.json').read_text());rows=[]
    if cohort.get('generation_locked') and a.stage not in ('capture',):
        raise ValueError('Formal inputs are being prepared; freeze the final method and comparison protocol before generation or scoring')
    if a.shard_index==0:save(root/(a.stage+'_batch.json'),dict(state='running',started_utc=datetime.now(timezone.utc).isoformat()))
    for index,item in enumerate(cohort['objects']):
        if index%a.shard_count!=a.shard_index:continue
        case=root/item['id'];case.mkdir(exist_ok=True);status_file=case/(a.stage+'_status.json')
        if status_file.exists() and json.loads(status_file.read_text())['state'] in ('completed','failed'):
            rows.append(json.loads(status_file.read_text()));continue
        row=dict(object=item['id'],state='running');save(status_file,row);started=time.monotonic()
        try:
            if a.stage=='capture':
                state=run_case(case,'capture',[ISAAC,ROOT/'scripts/capture_sim_fixture.py','--asset',item['asset_json'],
                    '--output',case/'capture','--views','6','--width','1024','--height','1024',
                    '--elevations-deg','25','60','--radius-m','.30','--render-device','cuda:0'])
                if state['state']!='completed' or not (case/'capture/metadata.json').exists():raise ValueError('Capture failed')
                sensor_package(case)
            elif a.stage=='ours':
                capture=wait_status(case/'capture_status.json',root/'capture_batch.json')
                if capture['state']!='completed':raise ValueError('Capture unavailable')
                state=run_case(case,'ours',[PY,ROOT/'scripts/codex_raw_reconstruct.py',
                    '--inputs',case/'sensor_inputs/inputs.json','--output',case/'ours','--max-versions','6',
                    '--construction-mode',cohort.get('construction_mode','measured')],a.perception_device)
                metadata=json.loads((case/'ours/metadata.json').read_text())
                row.update(episode_status=metadata['episode_status'],selected_asset=metadata['selected_asset'],
                    named_parts_exported=metadata['selected_asset_agent_authored_parts'],modeling_elapsed_s=metadata['modeling_elapsed_s'])
                if state['state']!='completed' or not metadata['selected_asset']:raise ValueError('No completed model output')
            elif a.stage=='colmap':
                ours=wait_status(case/'ours_status.json',root/'ours_batch.json')
                inputs=case/'ours/unknown_workspace/inputs.json'
                if not inputs.exists():raise ValueError('Shared segmented observations unavailable')
                state=run_case(case,'colmap',[PY,ROOT/'scripts/reconstruct_colmap_unknown.py',
                    '--inputs',inputs,'--output',case/'colmap','--gpu','3'])
                metadata=json.loads((case/'colmap/metadata.json').read_text())
                row.update(episode_status=metadata['episode_status'],failure=metadata.get('failure'),
                    model_requests=0,geometry_exported=(case/'colmap/mesh.ply').exists())
                if state['state']!='completed':raise ValueError('Native COLMAP failed; preserve stage diagnostic')
            elif a.stage=='viga':
                ours=wait_status(case/'ours_status.json',root/'ours_batch.json')
                if not ours.get('selected_asset'):raise ValueError('Shared measured preprocessing unavailable')
                from measurement_reference import measurement_candidates
                candidates=measurement_candidates(case/'ours/unknown_workspace')
                if not candidates:raise ValueError('No measured reference')
                measurement=candidates[-1]
                with (case/'viga_package.log').open('w') as log:
                    subprocess.run([str(PY),str(ROOT/'scripts/prepare_estimated_pose_package.py'),'--asset',str(measurement),
                        '--native-inputs',str(case/'ours/unknown_workspace/inputs.json'),'--output',str(case/'shared_observations')],
                        stdout=log,stderr=subprocess.STDOUT,check=True)
                save(case/'viga_preprocessing.json',dict(source=str(measurement),
                    dependency='Ours in-run segmentation and measured reconstruction; not independent end-to-end VIGA',
                    upstream_modeling_elapsed_s=ours.get('modeling_elapsed_s')))
                state=run_case(case,'viga',[PY,ROOT/'scripts/viga_reconstruct.py','--source',case/'shared_observations',
                    '--output-dir',case/'viga','--estimated-inputs','--max-rounds','3','--views','12'])
                if state['state']!='completed':raise ValueError('VIGA process did not complete')
            else:
                ours=wait_status(case/'ours_status.json',root/'ours_batch.json')
                wait_status(case/'viga_status.json',root/'viga_batch.json')
                if not ours.get('selected_asset'):raise ValueError('No Ours output; aggregate as failure')
                with (case/'evaluation.log').open('w') as log:
                    subprocess.run([str(PY),str(ROOT/'scripts/evaluate_raw_construction.py'),'--run',str(case/'ours'),
                        '--job',str(case/'ours_execution'),'--benchmark',str(root),'--object',item['id'],
                        '--output',str(case/'evaluation')],stdout=log,stderr=subprocess.STDOUT,check=True)
                from evaluate_uncalibrated_benchmark import evaluate
                evaluation=case/'evaluation';(evaluation/'viga').symlink_to(case/'viga',target_is_directory=True)
                result=evaluate(evaluation,'viga',20000)
                save(evaluation/'viga_result.json',result)
            row['state']='completed'
        except Exception as error:
            row.update(state='failed',error=f'{type(error).__name__}: {error}')
        row['elapsed_s']=time.monotonic()-started;save(status_file,row);rows.append(row)
        print(json.dumps(row),flush=True)
    if a.shard_count>1:
        rows=[]
        for item in cohort['objects']:
            path=root/item['id']/(a.stage+'_status.json')
            rows.append(json.loads(path.read_text()) if path.exists() else dict(object=item['id'],state='pending'))
    terminal=all(r['state'] in ('completed','failed') for r in rows)
    save(root/(a.stage+'_batch.json'),dict(state='completed' if terminal else 'running',objects=rows,
        passed=sum(r['state']=='completed' for r in rows),total=len(rows),
        scope='Execution status is not quality acceptance; all failures retained.'))


if __name__=='__main__':main()
