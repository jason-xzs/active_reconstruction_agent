"""Run unchanged E1/E3 mechanisms on additional development objects.

This is a saved-image controlled experiment, not a robot or complete C2 test.
The prior mesh uses views 0 and 4; editor withholding cannot erase that history.
"""
from _bootstrap import ROOT
import argparse
import json
import os
from pathlib import Path
import subprocess

from preflight_runner import snapshot_source, retire_execution_copy
from project_paths import WORKSPACE


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--output',type=Path,required=True)
    p.add_argument('--objects',nargs='+',default=['035_power_drill','051_large_clamp'])
    p.add_argument('--render-device',default='cuda:0')
    a=p.parse_args();out=a.output.resolve();out.mkdir(parents=True,exist_ok=False)
    config=json.loads((ROOT/'configs/experiments/reserved_r2_v1.json').read_text())
    if not set(a.objects)<=set(config['development_ids']):raise ValueError('Development instances only')
    frozen,_=snapshot_source(out,[])
    viga=WORKSPACE/'omnisugar/envs/viga/bin/python';isaac=WORKSPACE/'omnisugar/envs/isaac/bin/python'
    env=os.environ.copy();env.update(RECONSTRUCTION_WORKSPACE=str(WORKSPACE),AGENT_OFFLINE_ONLY='1',
        LD_LIBRARY_PATH=str(WORKSPACE/'omnisugar/envs/isaac/lib'),OMNI_KIT_ACCEPT_EULA='YES',
        OPENBLAS_NUM_THREADS='4',OMP_NUM_THREADS='4')
    jobs=[]
    for name in a.objects:
        case=out/name;case.mkdir()
        asset=ROOT/'data/benchmarks/ycb_sim_v1/isaac'/name/'asset.json'
        def job(stage,args):jobs.append(dict(object=name,stage=stage,argv=list(map(str,args))))
        job('capture',[isaac,frozen/'scripts/capture_sim_fixture.py','--asset',asset,
            '--output',case/'capture','--views','8','--render-device',a.render_device])
        job('initial_inputs',[viga,frozen/'scripts/prepare_fixture_baselines.py','--source',case/'capture',
            '--output',case/'initial_inputs','--train-ids','0','4'])
        job('prior',[viga,frozen/'scripts/benchmark_frozen_reconstruction.py','--method','open3d_tsdf',
            '--calibration',case/'initial_inputs/rgbd_calibration.json','--output',case/'prior','--voxel-m','.00075'])
        for stage,extra in [('four_cells',[]),('no_observability',['--disable-observability-gate'])]:
            job(stage,[viga,frozen/'scripts/benchmark_c2_four_cells.py','--model',case/'prior/mesh.ply',
                '--observations',case/'capture/observations.jsonl','--output',case/stage,'--disjoint-patches',*extra])
        job('local_gain',[viga,frozen/'scripts/benchmark_c2_local_views.py','--model',case/'prior/mesh.ply',
            '--observations',case/'capture/observations.jsonl','--patch-protocol',case/'four_cells/protocol.json',
            '--output',case/'local_gain'])
    (out/'plan.json').write_text(json.dumps(dict(jobs=jobs,API_calls=0,GT_generation=False,
        prior_image_ids=[0,4],validation_ids=[3,7],scope=__doc__),indent=2))
    (out/'status.json').write_text('{"state":"running"}')
    results=[];blocked=set()
    for j in jobs:
        if j['object'] in blocked:
            results.append(dict(**j,state='not_run_after_prerequisite_failure'))
        else:
            log=out/j['object']/(j['stage']+'.log')
            with log.open('w') as stream:
                code=subprocess.run(j['argv'],cwd=ROOT,env=env,stdout=stream,stderr=stream).returncode
            results.append(dict(**j,exit_code=code,state='completed' if code==0 else 'failed'))
            if code and j['stage'] in ('capture','initial_inputs','prior','four_cells'):blocked.add(j['object'])
        (out/'execution.json').write_text(json.dumps(results,indent=2))
    (out/'status.json').write_text(json.dumps(dict(state='completed',
        execution_failures=sum(r.get('exit_code',0)!=0 for r in results),quality_accepted=False,
        scope='Orchestration ended; read all mechanism outcomes, failures and limitations.')))
    print(retire_execution_copy(out))


if __name__=='__main__':main()
