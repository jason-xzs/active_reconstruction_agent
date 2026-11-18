"""Offline metrics for declared static-photo prefixes; never a robot-policy score."""
from _bootstrap import ROOT
import argparse,csv,json,shutil
from pathlib import Path
from evaluate_uncalibrated_benchmark import evaluate


def main():
    p=argparse.ArgumentParser();p.add_argument('--root',type=Path,required=True);a=p.parse_args();root=a.root.resolve()
    trials=json.loads((root/'status.json').read_text());rows=[]
    for obj in ('drill','clamp','assembly11'):
        original=ROOT/f'experiments/uncalibrated_loop_v8/backend_control/{obj}/backend_only'
        meta=json.loads((original/'metadata.json').read_text())
        trials.append(dict(object=obj,views=12 if obj=='assembly11' else 6,status='completed',latest_asset=meta['latest_asset'],model_requests=0,wall_time_s=None,source='existing_frozen_full_input_control'))
    for trial in trials:
        obj=trial['object'];n=trial['views'];row=dict(object=obj,photos=n,status=trial['status'],model_requests=0,wall_time_s=trial.get('wall_time_s'))
        if trial['status']=='completed':
            case=root/'evaluation'/f'{obj}_{n:02d}';case.mkdir(parents=True,exist_ok=True)
            asset=Path(trial['latest_asset'])
            if not (case/'estimated_tsdf').exists():(case/'estimated_tsdf').symlink_to(asset,target_is_directory=True)
            shutil.copy2(ROOT/f'experiments/uncalibrated_benchmark_v2/{obj}/source_selection.json',case/'source_selection.json')
            result=evaluate(case,'estimated_tsdf',20000);m=result['rigid_aligned_shape'];report=json.loads((asset/'report.json').read_text())
            row.update(distance_mm=m['symmetric_distance_mm']['mean'],missing_surface_distance_mm=m['gt_to_pred_distance_mm']['mean'],
                f2=m['fscore_at_2mm'],f5=m['fscore_at_5mm'],f10=m['fscore_at_10mm'],fused_views=len(report['fused_view_ids']),asset=str(asset),metrics=str(case/'offline_evaluation/estimated_tsdf.json'))
        rows.append(row)
        (root/'metrics_partial.json').write_text(json.dumps(rows,indent=2))
    (root/'metrics.json').write_text(json.dumps(dict(scope='Static-fixture prefixes, not active acquisition or policy superiority. Same input ordering/backend. GT used only in offline metrics; 20k fixed-seed area samples and rigid-only alignment, no scale fit.',rows=rows),indent=2))
    import matplotlib;matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    fig,axes=plt.subplots(1,2,figsize=(10,4))
    for obj in ('drill','clamp','assembly11'):
        selected=sorted([r for r in rows if r['object']==obj and r['status']=='completed'],key=lambda r:r['photos'])
        for ax,key in zip(axes,['distance_mm','f2']):ax.plot([r['photos'] for r in selected],[r[key] for r in selected],'o-',label=obj)
    for ax,label in zip(axes,['Surface distance (mm, lower is better)','F-score at 2 mm (higher is better)']):
        ax.set(xlabel='Input photos',ylabel=label);ax.grid(alpha=.25);ax.legend()
    fig.suptitle('Static photos: added observations through the current backend');fig.tight_layout();fig.savefig(root/'photo_count_quality.png',dpi=160);plt.close(fig)
    print(json.dumps(rows))


if __name__=='__main__':main()
