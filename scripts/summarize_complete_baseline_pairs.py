"""Object-paired summaries of complete development baselines, with no new model calls."""
from _bootstrap import ROOT
import argparse,csv,json
from pathlib import Path
import numpy as np
from build_release_report import collect


def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--release',type=Path,required=True);p.add_argument('--output',type=Path,required=True);a=p.parse_args()
    data=collect(a.release);objects=data['ours'];n=len(objects)
    if n!=10 or any(v['completed']!=n for v in data['baselines'].values()):raise ValueError('Require every declared baseline output, including terminal failures')
    rows=[];parts={p['object']:p for p in data['parts']}
    for ours in objects:
        identity=ours['object'];row=dict(object=identity)
        for method in ['ours','viga','procedura']:
            result=ours if method=='ours' else next(x for x in data['baselines'][method]['rows'] if x['object']==identity)
            for metric in ['surface_mm','f2','f5']:
                if result.get(metric) is None:raise ValueError('Missing paired metric: '+identity+' '+method+' '+metric)
                row[method+'_'+metric]=result[metric]
            part=parts[identity][method]
            if part is None:raise ValueError('Part review is not frozen for every object')
            row[method+'_supported_fraction']=part['supported_units']/part['required_units']
            row[method+'_editable_fraction']=part['editable_units']/part['required_units']
        rows.append(row)
    rng=np.random.default_rng(20261120);indices=rng.integers(0,n,(20000,n));comparisons={}
    for method in ['viga','procedura']:
        result={}
        for metric in ['surface_mm','f2','f5','supported_fraction','editable_fraction']:
            delta=np.array([r['ours_'+metric]-r[method+'_'+metric] for r in rows]);sample=delta[indices].mean(1)
            improve=delta<0 if metric=='surface_mm' else delta>0
            result[metric]=dict(ours_minus_baseline_mean=float(delta.mean()),ci95_object_bootstrap=np.quantile(sample,[.025,.975]).tolist(),
                ours_better_objects=int(improve.sum()),equal_objects=int((delta==0).sum()),objects=n)
        comparisons[method]=result
    out=a.output;out.mkdir(parents=True,exist_ok=False)
    report=dict(objects=n,replicates=20000,seed=20261120,comparisons=comparisons,rows=rows,
        formal_test=False,model_calls=0,part_counts_source='Frozen photo inventories and independent-context model reviews, not human labels',
        part_aggregation='Equal weight per object for confidence intervals; unit-count totals are reported separately',
        limitation='RGB baselines lack Ours dense depth; descriptive system comparisons cannot isolate an Agent effect. Development selection and VLM bias remain.')
    (out/'summary.json').write_text(json.dumps(report,indent=2))
    with (out/'object_pairs.csv').open('w') as f:
        writer=csv.DictWriter(f,fieldnames=list(rows[0]));writer.writeheader();writer.writerows(rows)
    print(json.dumps(comparisons))


if __name__=='__main__':main()
