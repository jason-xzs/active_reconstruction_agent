"""Bounded, fully recorded source-only parameter fitting of an authored program.

This pilot proposes an edit; it does not overwrite the original, certify semantic
correctness, or promote a formal method. Every compiled candidate counts as work.
"""
from _bootstrap import ROOT
import argparse,hashlib,itertools,json,subprocess,time
from pathlib import Path
import numpy as np
import trimesh
from run_development_cohort import save
from harness.uncalibrated_workspace import BLENDER
from geometry.program_candidate_check import compare_candidates

def main():
    p=argparse.ArgumentParser();p.add_argument('--plan',type=Path,required=True);p.add_argument('--output',type=Path,required=True);a=p.parse_args()
    plan=json.loads(a.plan.read_text());out=a.output.resolve();out.mkdir(parents=True,exist_ok=False)
    source=Path(plan['source_asset']);fit_path=Path(plan['fit']);fit=json.loads(fit_path.read_text());template=Path(plan['template']).read_text()
    sha=lambda p:hashlib.sha256(Path(p).read_bytes()).hexdigest()
    if sha(source/'candidate.ply')!=fit['input_sha256'][fit['source_mesh']]:raise ValueError('Fitting alignment is not from starting asset')
    for path,digest in fit['input_sha256'].items():
        if sha(path)!=digest:raise ValueError('Frozen source evidence changed')
    save(out/'protocol.json',dict(**plan,source_files_sha256={str(p):sha(p) for p in (source/'scene.blend',source/'candidate.ply',fit_path,Path(plan['template']))},
        objective='Mean per-view fit-pixel depth clipped at 10 mm / 10 + (1 - retained-depth-support IoU)',
        no_GT=True,formal_method_replaced=False,API_calls=0,extra_development_candidates=True,
        original_six_version_run_budget_unchanged=True,cost_scope='Additional separately reported parameter-search pilot'))
    def blender(script,args,log):
        with log.open('w') as stream:subprocess.run([str(BLENDER),'--background','--factory-startup','--threads','4','--python-exit-code','1','--python',str(ROOT/'scripts'/script),'--',*map(str,args)],stdout=stream,stderr=stream,check=True)
    blender('blender_part_measurements.py',['--scene',source/'scene.blend','--output',out/'original_parts.json'],out/'original_parts.log')
    part_hashes={r['name']:r['evaluated_geometry_sha256'] for r in json.loads((out/'original_parts.json').read_text())['parts']}
    original=trimesh.load(source/'candidate.ply',force='mesh',process=False)
    rows=[];keys=list(plan['parameters']);combinations=list(itertools.product(*(plan['parameters'][k] for k in keys)))
    for index,values in enumerate([None]+combinations):
        started=time.monotonic();params=None if values is None else dict(zip(keys,values));case=out/f'candidate_{index:02d}';case.mkdir()
        try:
            if params is None:mesh=original
            else:
                code=case/'edit.py';code.write_text('PARAMS = '+repr(params)+'\n'+template)
                blender('blender_unknown_asset.py',['--directory',case,'--previous',source,'--code',code],case/'compile.log')
                blender('blender_part_measurements.py',['--scene',case/'scene.blend','--output',case/'parts.json'],case/'measure.log')
                now={r['name']:r['evaluated_geometry_sha256'] for r in json.loads((case/'parts.json').read_text())['parts']}
                if set(now)!=set(part_hashes):raise ValueError('Parameter fit changed part names/count')
                unchanged=[n for n in now if n not in plan['editable_parts']]
                if any(now[n]!=part_hashes[n] for n in unchanged):raise ValueError('Unrelated evaluated geometry changed')
                mesh=trimesh.load(case/'candidate.ply',force='mesh',process=False)
            check=compare_candidates(original,mesh,fit['measurement'],fit,output=case/'source_check')
            stats=[r['second'] for r in check['views']]
            objective=float(np.mean([r['fit_clipped_depth_mm']/10+1-r['retained_depth_support_iou'] for r in stats]))
            row=dict(index=index,parameters=params,state='evaluated',objective_fit=objective,
                depth_check_mm=float(np.mean([r['check_clipped_depth_mm'] for r in stats])),
                support_iou=float(np.mean([r['retained_depth_support_iou'] for r in stats])),
                source_view_ids=check['accepted_source_view_ids'],unchanged_parts_verified=params is not None,
                output=str(case),elapsed_s=time.monotonic()-started)
        except Exception as error:row=dict(index=index,parameters=params,state='failed',error=str(error),elapsed_s=time.monotonic()-started)
        rows.append(row);save(out/'results.json',dict(state='running',candidates=rows));print(json.dumps(row),flush=True)
    candidates=[r for r in rows if r['state']=='evaluated'];best=min(candidates,key=lambda r:r['objective_fit']) if candidates else None
    baseline=rows[0];supported=bool(best and baseline['state']=='evaluated' and best['index']!=0 and
        best['depth_check_mm']<=baseline['depth_check_mm'] and best['support_iou']>=baseline['support_iou'])
    save(out/'results.json',dict(state='completed',candidates=rows,proposed=best,source_checks_nonworse=supported,
        semantic_review_required=True,formal_method_replaced=False,quality_gain_claimed=False,GT_used=False))

if __name__=='__main__':main()
