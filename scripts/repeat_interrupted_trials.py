"""Separately repeat infrastructure-interrupted trials under archived source.

Original outcomes remain untouched. This post-hoc recovery policy is explicitly
recorded; algorithm failures and low metrics are never eligible for repetition.
"""
from _bootstrap import ROOT
import argparse
from concurrent.futures import ThreadPoolExecutor,as_completed
from datetime import datetime,timezone
import hashlib,json,os,subprocess,time,uuid,zipfile
from pathlib import Path
from project_paths import WORKSPACE


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--study',type=Path,required=True);p.add_argument('--output',type=Path,required=True)
    p.add_argument('--execute',action='store_true');a=p.parse_args()
    study=a.study.resolve();out=a.output.resolve();out.mkdir(parents=True,exist_ok=False)
    plan=json.loads((study/'plan.json').read_text());protocol=json.loads((study/'protocol.json').read_text())
    manifest=json.loads((study/'frozen_source/source_manifest.json').read_text());hashes=manifest['files_sha256']
    jobs=[]
    for job in plan['jobs']:
        old=Path(job['run']);proof=old/'interruption.json'
        if not proof.exists():continue
        d=json.loads(proof.read_text())
        if d.get('reason')!='process_disappeared_without_exit_record' or d.get('live_processes'):
            raise ValueError('Only explicitly audited infrastructure interruptions are eligible')
        run=out/job['condition']/job['object']/job['method']
        stages=[{**stage,'argv':[str(run) if value==str(old) else value for value in stage['argv']]}
                for stage in job['stages']]
        jobs.append(dict(object=job['object'],condition=job['condition'],method=job['method'],run=str(run),
            original_run=str(old),original_interruption=d,stages=stages))
    if not jobs:raise ValueError('No audited interruption to repeat')
    frozen=ROOT/'.runtime'/uuid.uuid4().hex;frozen.mkdir()
    with zipfile.ZipFile(study/'frozen_source/source_snapshot.zip') as archive:
        for name,expected in hashes.items():
            target=frozen/name
            if not target.resolve().is_relative_to(frozen):raise ValueError('Invalid source member')
            data=archive.read(name)
            if hashlib.sha256(data).hexdigest()!=expected:raise ValueError('Archived source hash changed')
            target.parent.mkdir(parents=True,exist_ok=True);target.write_bytes(data)
    for name in ('assets','vendor','weights','outputs'):
        if (ROOT/name).exists():(frozen/name).symlink_to((ROOT/name).resolve(),target_is_directory=True)
    declared=dict(jobs=jobs,workers=plan['workers'],frozen_source=str(frozen),files_sha256=hashes,
        planned_at_utc=datetime.now(timezone.utc).isoformat(),original_outcomes_modified=False,
        selection_rule='All and only disappeared-process interruptions audited before this repeat plan; one extra attempt each, regardless of its outcome.',
        algorithm_failure_retries=False,posthoc_recovery_policy=True,
        scope=__doc__,original_source_archive=str(study/'frozen_source/source_snapshot.zip'))
    (out/'plan.json').write_text(json.dumps(declared,indent=2));(out/'protocol.json').write_text(json.dumps(protocol,indent=2))
    (out/'status.json').write_text('{"state":"queued"}')
    if not a.execute:return
    # Preserve original concurrency and finish its planned tasks first. The
    # source archive was verified/restored before the main runner can retire it.
    while not (study/'status.json').exists():time.sleep(15)
    if json.loads((study/'status.json').read_text()).get('state')!='completed':
        raise ValueError('Main study must finish before separate repetition')
    env=os.environ.copy();env.update(RECONSTRUCTION_WORKSPACE=str(WORKSPACE),
        GPT6_ASTRA_BASE_URL='https://ai2robcowork.site/openai/v1',OMNI_KIT_ACCEPT_EULA='YES',
        LD_LIBRARY_PATH=str(WORKSPACE/'omnisugar/envs/isaac/lib'))
    for role in ('','_ACTION','_RECONSTRUCTION','_PERCEPTION'):
        env['AGENT'+role+'_MODEL']=protocol['model']['name']
        env['AGENT'+role+'_REASONING_EFFORT']=protocol['model']['reasoning_effort']
    (out/'status.json').write_text('{"state":"running"}')
    def run(job):
        result={k:v for k,v in job.items() if k!='stages'};result['stages']=[]
        target=Path(job['run']);target.parent.mkdir(parents=True,exist_ok=True)
        for name,expected in hashes.items():
            if hashlib.sha256((frozen/name).read_bytes()).hexdigest()!=expected:raise ValueError('Frozen source changed')
        for stage in job['stages']:
            command=[str(frozen/Path(v).relative_to(ROOT)) if v.startswith(str(ROOT/'scripts')+'/') else v for v in stage['argv']]
            log=target.parent/(job['method']+'_'+stage['stage']+'.log')
            with log.open('w') as stream:code=subprocess.run(command,env=env,cwd=ROOT,stdout=stream,stderr=stream).returncode
            result['stages'].append(dict(stage=stage['stage'],exit_code=code,argv=command))
            if not (target/'metadata.json').exists():break
        for filename,key in [('metadata.json','episode'),('delivery/delivery.json','delivery'),('tsdf_evaluation/report.json','evaluation')]:
            path=target/filename
            if path.exists():result[key]=json.loads(path.read_text())
        saved=target/'source_manifest.json';result['same_frozen_source']=saved.exists() and json.loads(saved.read_text())['files_sha256']==hashes
        return result
    results=[]
    with ThreadPoolExecutor(max_workers=plan['workers']) as pool:
        for future in as_completed([pool.submit(run,j) for j in jobs]):
            results.append(future.result());(out/'results.json').write_text(json.dumps(results,indent=2))
    (out/'status.json').write_text(json.dumps(dict(state='completed',ended=len(results),planned=len(jobs),
        original_outcomes_modified=False,complete_asset_acceptance=False)))


if __name__=='__main__':main()
