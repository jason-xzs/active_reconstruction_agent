"""Object-level development statistics; never drop missing predictions from F scores."""
from _bootstrap import ROOT
import argparse
import csv
import json
from pathlib import Path
import numpy as np
import trimesh


def mean_interval(values):
    values=np.asarray(values,dtype=float)
    if not len(values):return None
    samples=np.random.default_rng(1719).choice(values,(10000,len(values)),replace=True).mean(1)
    return dict(mean=float(values.mean()),median=float(np.median(values)),
        bootstrap_95_percent_interval=np.quantile(samples,[.025,.975]).tolist(),objects=len(values))


def summarize(root,include_colmap=False):
    cohort=json.loads((root/'cohort.json').read_text());rows=[]
    for stage in ('capture','ours','viga','evaluate'):
        state=root/(stage+'_batch.json')
        if not state.exists() or json.loads(state.read_text())['state']!='completed':
            raise ValueError('All declared jobs must be terminal before aggregation: '+stage)
    mapping={'measurement':'estimated_tsdf','ours':'codex','viga':'viga'}
    native={}
    if include_colmap:
        path=root/'colmap_evaluation.json'
        if not path.exists():raise ValueError('COLMAP evaluation is not complete')
        native={r['object']:r for r in json.loads(path.read_text())['objects']}
        if len(native)!=len(cohort['objects']):raise ValueError('COLMAP cohort is incomplete')
        mapping['colmap']='colmap'
    for item in cohort['objects']:
        case=root/item['id']
        for name,method in mapping.items():
            row=dict(object=item['id'],source=item['source'],method=name,geometry_evaluated=False,
                f2=0.,f5=0.,coverage_2mm=0.,surface_mm=None,modeling_status=None,
                dimension_mae_mm=None,named_parts_exported=None,geometry_failure_reason=None)
            result=case/'evaluation/offline_evaluation'/(method+'.json')
            data=native.get(item['id']) if name=='colmap' else (json.loads(result.read_text()) if result.exists() else None)
            if data and data.get('status','evaluated')=='evaluated':
                m=data['rigid_aligned_shape']
                row.update(geometry_evaluated=True,surface_mm=m['symmetric_distance_mm']['mean'],
                    f2=m['fscore_at_2mm'],f5=m['fscore_at_5mm'],coverage_2mm=m['recall_at_2mm'])
                aligned=Path(data['prediction_directory'])/'offline_aligned.ply' if name=='colmap' else result.parent/(method+'_aligned.ply')
                selection=case/'source_selection.json'
                if aligned.exists() and selection.exists():
                    source=Path(json.loads(selection.read_text())['source'])
                    prediction=trimesh.load(aligned,force='mesh',process=False)
                    reference=trimesh.load(source/'gt_mesh.ply',force='mesh',process=False)
                    row['dimension_mae_mm']=float(np.mean(abs(prediction.extents-reference.extents))*1000)
            else:
                prediction=(Path(data['prediction_directory']) if name=='colmap' and data else case/('ours' if name in ('measurement','ours') else name))/'mesh.ply'
                if prediction.exists():
                    raise ValueError('Exported prediction lacks geometry evaluation; repair evaluation before aggregation: '+str(prediction))
                status=case/'evaluate_status.json'
                row['geometry_failure_reason']=(data.get('failure') if name=='colmap' and data else
                    json.loads(status.read_text()).get('error','not evaluated') if status.exists() else 'not evaluated')
            metadata=(Path(data['prediction_directory']) if name=='colmap' and data else case/name)/'metadata.json'
            if name!='measurement' and metadata.exists():
                meta=json.loads(metadata.read_text())
                row.update(modeling_status=meta.get('episode_status'),
                    named_parts_exported=meta.get('selected_asset_agent_authored_parts'))
            rows.append(row)
    summary={}
    for method in mapping:
        subset=[r for r in rows if r['method']==method]
        summary[method]=dict(total_objects=len(subset),evaluated_objects=sum(r['geometry_evaluated'] for r in subset),
            f2_all_objects=mean_interval([r['f2'] for r in subset]),f5_all_objects=mean_interval([r['f5'] for r in subset]),
            surface_mm_available_only=mean_interval([r['surface_mm'] for r in subset if r['surface_mm'] is not None]),
            dimension_mae_mm_available_only=mean_interval([r['dimension_mae_mm'] for r in subset if r['dimension_mae_mm'] is not None]),
            named_part_files_exported=sum(r['named_parts_exported'] is True for r in subset),
            named_part_correctness='Not determined by file export; independent review required')
    paired={}
    for baseline in [name for name in mapping if name!='ours']:
        differences=[]
        for item in cohort['objects']:
            ours=next(r for r in rows if r['object']==item['id'] and r['method']=='ours')
            other=next(r for r in rows if r['object']==item['id'] and r['method']==baseline)
            differences.append(ours['f2']-other['f2'])
        paired['ours_minus_'+baseline]=dict(f2=mean_interval(differences),
            positive_objects=sum(x>1e-8 for x in differences),negative_objects=sum(x< -1e-8 for x in differences),
            ties=sum(abs(x)<=1e-8 for x in differences))
    by_source={source:{method:dict(objects=len([r for r in rows if r['source']==source and r['method']==method]),
        f2=mean_interval([r['f2'] for r in rows if r['source']==source and r['method']==method]))
        for method in mapping} for source in sorted({r['source'] for r in rows})}
    report=dict(rows=rows,methods=summary,paired=paired,by_source=by_source,formal_test=False,
        confidence_interval_scope='Object-level percentile bootstrap on this development cohort; not a proof of generalization or a statistical-power guarantee.',
        missing_output_policy='F2/F5/coverage zero; distance undefined with explicit evaluated/total denominator.',
        measurement_scope='In-run measurement reference, not an independent end-to-end baseline.',
        viga_scope=cohort['viga_scope'],robot_acquisition=False)
    (root/'summary.json').write_text(json.dumps(report,indent=2))
    with (root/'results.csv').open('w') as stream:
        writer=csv.DictWriter(stream,fieldnames=list(rows[0]));writer.writeheader();writer.writerows(rows)
    print(json.dumps({k:v for k,v in report.items() if k!='rows'}))


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--root',type=Path,required=True)
    p.add_argument('--include-colmap',action='store_true');a=p.parse_args()
    summarize(a.root.resolve(),a.include_colmap)
