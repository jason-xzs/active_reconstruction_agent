"""All-method, predeclared depth-dimension diagnostic; preserve every outcome."""
from _bootstrap import ROOT
import argparse, concurrent.futures, hashlib, json, os, shutil, subprocess, sys, time
from pathlib import Path


def main():
    p=argparse.ArgumentParser();p.add_argument('--protocol',type=Path,required=True)
    a=p.parse_args();protocol=json.loads(a.protocol.read_text());root=a.protocol.parent
    def run(row):
        out=Path(row['output']);status=out.parent/(row['method']+'_status.json')
        out.parent.mkdir(parents=True,exist_ok=True)
        if status.exists():return json.loads(status.read_text())
        command=[sys.executable,str(ROOT/'scripts/fit_program_depth.py'),'--mesh',str(Path(row['source'])/'mesh.ply'),
                 '--measurement',row['measurement'],'--output',str(out)]
        start=time.monotonic()
        with (out.parent/(row['method']+'_fit.log')).open('w') as log:
            result=subprocess.run(command,stdout=log,stderr=subprocess.STDOUT)
        record=dict(**row,state='completed' if result.returncode==0 else 'failed',elapsed_s=time.monotonic()-start)
        status.write_text(json.dumps(record,indent=2));print(json.dumps(record),flush=True)
        return record
    with concurrent.futures.ThreadPoolExecutor(max_workers=3) as pool:
        rows=list(pool.map(run,protocol['cases']))
    # Freeze every generation before the first evaluator opens a reference.
    frozen=dict(cases=rows,mesh_sha256={r['output']:hashlib.sha256((Path(r['output'])/'mesh.ply').read_bytes()).hexdigest()
        for r in rows if r['state']=='completed'},all_predictions_terminal=True)
    (root/'depth_fit_frozen.json').write_text(json.dumps(frozen,indent=2))
    from evaluate_uncalibrated_benchmark import evaluate
    table=[]
    for row in rows:
        record={k:row[k] for k in ('object','method','state')}
        for label,source in [('before',Path(row['source'])),('after',Path(row['output']))]:
            if label=='after' and row['state']!='completed':continue
            case=root/'depth_fit_evaluation'/row['object']/row['method']/label
            case.mkdir(parents=True,exist_ok=True);generated=case/'codex';generated.mkdir(exist_ok=True)
            shutil.copy2(source/'mesh.ply',generated/'mesh.ply')
            (generated/'metadata.json').write_text(json.dumps(dict(episode_status='completed',construction_mode='program',
                original_method=row['method'],classification='frozen conditional depth-refinement diagnostic')))
            selection=ROOT/'experiments/uncalibrated_loop_v17/development10'/row['object']/'source_selection.json'
            shutil.copy2(selection,case/'source_selection.json')
            result=evaluate(case,'codex',20000);m=result['rigid_aligned_shape']
            record[label]=dict(distance_mm=m['symmetric_distance_mm']['mean'],f2=m['fscore_at_2mm'])
        if row['state']=='completed':
            fit=json.loads((Path(row['output'])/'fit.json').read_text())
            record.update(accepted=fit['accepted'],scale=fit['applied_scale'],source_before=fit['before']['check'],source_after=fit['proposed']['check'])
        table.append(record);(root/'depth_fit_results.json').write_text(json.dumps(table,indent=2))
        print(json.dumps(record),flush=True)


if __name__=='__main__':main()
