"""Keep conditional cleanup diagnostics separate from the frozen raw-input cohort."""
from _bootstrap import ROOT
import argparse,json,shutil,time
from pathlib import Path
import numpy as np
import trimesh
from evaluate_uncalibrated_benchmark import evaluate
from run_development_cohort import save


def main():
    p=argparse.ArgumentParser();p.add_argument('--root',type=Path,required=True);a=p.parse_args();root=a.root.resolve()
    effective={r['object']:r for r in json.loads((root/'effective10.json').read_text())['objects']};rows=[]
    for label,identity in [('cleanup_A_corrected','fusion_53461_a5942665'),('cleanup_B','fusion_53438_cbae3473'),('cleanup_D_plane','fusion_53728_43e862fe')]:
        job=root/(label+'_execution')
        while not (job/'status.json').exists() or json.loads((job/'status.json').read_text())['state']=='running':time.sleep(10)
        run=root/label;case=root/(label+'_evaluation');case.mkdir(exist_ok=True)
        row=dict(object=identity,repair=label,scope='Conditional development diagnostic, not substituted into raw cohort')
        try:
            meta=json.loads((run/'metadata.json').read_text());summary=json.loads((run/'harness/summary.json').read_text())
            selected=Path(summary['latest_asset']);before=effective[identity]
            shutil.copy2(root/'development10'/identity/'source_selection.json',case/'source_selection.json')
            if not (case/'estimated_tsdf').exists():(case/'estimated_tsdf').symlink_to(selected,target_is_directory=True)
            if not (case/'codex').exists():(case/'codex').symlink_to(run,target_is_directory=True)
            result=evaluate(case,'codex',20000);m=result['rigid_aligned_shape']
            gt_source=Path(json.loads((case/'source_selection.json').read_text())['source'])
            aligned=trimesh.load(case/'offline_evaluation/codex_aligned.ply',force='mesh',process=False)
            gt=trimesh.load(gt_source/'gt_mesh.ply',force='mesh',process=False)
            row.update(state='evaluated',selected=str(selected),generation_status=meta['episode_status'],
                before={k:before[k] for k in ('surface_mm','f2','f5','dimension_mae_mm')},
                after=dict(surface_mm=m['symmetric_distance_mm']['mean'],f2=m['fscore_at_2mm'],f5=m['fscore_at_5mm'],
                    dimension_mae_mm=float(np.abs(aligned.extents-gt.extents).mean()*1000)),
                reviews=summary['reviews'],GT_only_after_generation=True)
        except Exception as e:row.update(state='failed',error=f'{type(e).__name__}: {e}')
        rows.append(row);save(root/'conditional_repairs.json',rows);print(json.dumps(row),flush=True)


if __name__=='__main__':main()
