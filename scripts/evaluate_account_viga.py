"""Evaluate the terminal account cohort with the existing common shape protocol."""
from _bootstrap import ROOT
import csv
import argparse
import hashlib
import json
import shutil
from pathlib import Path
import numpy as np
import trimesh
from evaluate_uncalibrated_benchmark import evaluate


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--run',type=Path,required=True)
    parser.add_argument('--benchmark-root',type=Path,required=True)
    args=parser.parse_args();run=args.run.resolve()
    objects=('drill','clamp','assembly11')
    for obj in objects:
        state=json.loads((run/(obj+'_account_execution')/'status.json').read_text())['state']
        if state not in ('completed','failed','interrupted','stopped'):
            raise ValueError('Freeze all predictions before reading evaluation references')
    rows=[]
    for obj in objects:
        case=run/'viga_evaluation'/obj;case.mkdir(parents=True,exist_ok=False)
        old=args.benchmark_root.resolve()/obj
        shutil.copy2(old/'source_selection.json',case/'source_selection.json')
        (case/'estimated_tsdf').symlink_to(old/'estimated_tsdf',target_is_directory=True)
        output=run/'viga_account'/obj;(case/'viga').symlink_to(output,target_is_directory=True)
        result=evaluate(case,'viga',20000)
        row=dict(object=obj,method='VIGA',variant='current_account',model='gpt-6-sol',reasoning_effort='medium',
            source_asset=str(output),generation_status=result.get('generation_status',result['status']),
            surface_mm=None,precision_2mm=None,coverage_2mm=None,f2=None,size_error_xyz_mm=None,
            visual_geometry_1_10=None,visual_semantic_1_10=None,visual_aesthetics_1_10=None)
        if result['status']=='evaluated':
            m=result['rigid_aligned_shape'];aligned=trimesh.load(case/'offline_evaluation/viga_aligned.ply',force='mesh',process=False)
            source=Path(json.loads((old/'source_selection.json').read_text())['source'])
            reference=trimesh.load(source/'gt_mesh.ply',force='mesh',process=False)
            row.update(surface_mm=m['symmetric_distance_mm']['mean'],precision_2mm=m['precision_at_2mm'],
                coverage_2mm=m['recall_at_2mm'],f2=m['fscore_at_2mm'],size_error_xyz_mm=json.dumps(((aligned.extents-reference.extents)*1000).tolist()))
        metadata=json.loads((output/'metadata.json').read_text())
        row['completion_reason']=metadata.get('completion_reason')
        row['agent_finished']=metadata.get('ended')
        rows.append(row)
    with (run/'viga_current.csv').open('w') as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)
    usage=[]
    for folder in [run/'viga_drill',*[run/'viga_account'/x for x in objects]]:
        for p in sorted(folder.glob('account_calls/*/decision_transport.json')):
            d=json.loads(p.read_text());d.update(path=str(p));usage.append(d)
    totals=dict(calls=len(usage),input_tokens=0,cached_input_tokens=0,output_tokens=0,uncached_input_tokens=0,
        unknown_usage_calls=sum(not bool(d['reported_terminal_usage']) for d in usage))
    for d in usage:
        for u in d['reported_terminal_usage']:
            for k in ('input_tokens','cached_input_tokens','output_tokens'):totals[k]+=u.get(k,0)
            totals['uncached_input_tokens']+=u.get('input_tokens',0)-u.get('cached_input_tokens',0)
    (run/'viga_evaluation/summary.json').write_text(json.dumps(dict(rows=rows,usage=totals,
        all_predictions_terminal_before_GT=True,scale_fitted=False,API_key_used=False,
        manuscript_modified=False,scope='Current-model local VIGA integration; no new native editing or semantic review yet'),indent=2))
    (run/'usage_audit.json').write_text(json.dumps(dict(totals=totals,calls=usage),indent=2))
    print(json.dumps(dict(rows=rows,usage=totals),ensure_ascii=False))


if __name__=='__main__':main()
