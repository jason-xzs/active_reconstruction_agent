"""Paired account-Codex runs from identical frozen measured surfaces.

This isolates the complete interactive evidence/edit loop versus one initial
review and code decision; it is not a native VIGA/Procedura reproduction.
"""
from _bootstrap import ROOT
import argparse,hashlib,json,os,subprocess,sys
from pathlib import Path
from preflight_runner import snapshot_source,retire_execution_copy
from project_paths import WORKSPACE


def main():
    p=argparse.ArgumentParser();p.add_argument('--output',type=Path,required=True)
    p.add_argument('--experience-library',type=Path,required=True)
    a=p.parse_args();out=a.output.resolve();out.mkdir(parents=True,exist_ok=False)
    source=ROOT/'experiments/uncalibrated_benchmark_v2';cases=['drill','clamp','assembly11']
    memory=a.experience_library.resolve()
    protocol=dict(objects=cases,model=os.getenv('AGENT_MODEL'),reasoning_effort=os.getenv('AGENT_REASONING_EFFORT'),
        fixed_sensor_inputs=True,initial_surface='same observation-estimated refined RGB-D fusion',
        single_pass='One initial inspect_asset packet and one code decision; no result feedback or retries',
        iterative='Same initial packet; may query further current evidence, edit, inspect and correct',
        controlled_factors=['sensor manifest','initial measured surface','model','reasoning effort','shipped workflows','frozen learned examples'],
        variable_factors=['additional evidence queries','feedback','number of edit decisions'],
        scope='Development ablation of interactive harness support, not a novel backbone or equal-token selector test',
        memory_sha256={p.name:hashlib.sha256(p.read_bytes()).hexdigest() for p in memory.glob('*.json')},
        real_robot=False,GT_online=False)
    (out/'protocol.json').write_text(json.dumps(protocol,indent=2))
    frozen,_=snapshot_source(out,[sys.executable,str(ROOT/'scripts/codex_fixed_reconstruct.py')])
    env=dict(os.environ,RECONSTRUCTION_WORKSPACE=str(WORKSPACE),
        PYTHONPATH=str(frozen/'src')+':'+str(frozen/'scripts'),OPENBLAS_NUM_THREADS='1',OMP_NUM_THREADS='1')
    rows=[];state='failed'
    try:
        # Exercise the exact archived interfaces and installed dependency path.
        check=subprocess.run([sys.executable,'-c',
            'import json,sys;from project_paths import WORKSPACE;sys.path.insert(0,str(WORKSPACE/"omnisugar/software/open3d-baseline-py311"));import open3d;from harness.workflows import preflight;print(json.dumps(preflight()))'],
            env=env,cwd=frozen,capture_output=True,text=True,check=True)
        (out/'frozen_preflight.json').write_text(check.stdout)
        for name in cases:
            case=out/name;case.mkdir()
            for shared in ('estimated_tsdf','source_selection.json'):(case/shared).symlink_to(source/name/shared,target_is_directory=shared=='estimated_tsdf')
            for mode in ('single-pass','iterative'):
                method=mode.replace('-','_');destination=case/method
                command=[sys.executable,str(frozen/'scripts/codex_fixed_reconstruct.py'),
                    '--asset',str(source/name/'estimated_tsdf'),'--inputs',str(source/name/'sensor_inputs/inputs.json'),
                    '--output',str(destination),'--mode',mode,'--memory-mode','frozen','--experience-library',str(memory)]
                print(json.dumps(dict(event='start',object=name,mode=mode)),flush=True)
                with (case/(method+'.log')).open('w') as stream:
                    result=subprocess.run(command,env=env,cwd=frozen,stdout=stream,stderr=stream)
                meta=destination/'metadata.json'
                row=dict(object=name,method=method,exit_code=result.returncode,
                    metadata=json.loads(meta.read_text()) if meta.exists() else None)
                rows.append(row);(out/'runs.json').write_text(json.dumps(rows,indent=2))
                print(json.dumps(dict(event='terminal',object=name,mode=mode,exit_code=result.returncode,
                    status=row['metadata']['episode_status'] if row['metadata'] else 'no_metadata')),flush=True)
                if not meta.exists():raise RuntimeError('Setup failed before terminal model metadata; stop cohort and repair the shared entry point')
        state='completed' if all(r['metadata']['episode_status']=='completed' for r in rows) else 'failed'
    finally:
        (out/'status.json').write_text(json.dumps(dict(state=state)))
        retire_execution_copy(out)
    # Offline evaluation happens only after all six predictions are frozen.
    from evaluate_uncalibrated_benchmark import evaluate,METHODS
    METHODS.update(single_pass='mesh.ply',iterative='mesh.ply')
    results=[]
    for name in cases:
        for method in ('single_pass','iterative'):
            result=evaluate(out/name,method,20000);results.append(dict(object=name,**result))
            (out/'geometry_results.json').write_text(json.dumps(results,indent=2))
    print(json.dumps(dict(event='evaluated',rows=len(results))),flush=True)


if __name__=='__main__':main()
