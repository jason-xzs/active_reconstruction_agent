"""Re-evaluate a frozen comparison without altering its original files or paper."""
from _bootstrap import ROOT
import argparse,csv,json,shutil
from pathlib import Path
from evaluate_uncalibrated_benchmark import evaluate,METHODS


def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--source',type=Path,required=True)
    p.add_argument('--output',type=Path,required=True);a=p.parse_args();a.output.mkdir(parents=True,exist_ok=False)
    labels={'raw_tsdf':'DA3 + TSDF','estimated_tsdf':'DA3 + overlap refinement','viga':'VIGA','procedura':'Procedura','codex':'Ours'}
    rows=[]
    for name in ('drill','clamp','assembly11'):
        source=a.source.resolve()/name;case=a.output/name;case.mkdir()
        shutil.copy2(source/'source_selection.json',case/'source_selection.json')
        for method in METHODS:(case/method).symlink_to(source/method,target_is_directory=True)
        for method in METHODS:
            result=evaluate(case,method,20000)
            meta_path=source/method/'metadata.json';meta=json.loads(meta_path.read_text()) if meta_path.exists() else {}
            row=dict(object=name,method=labels[method],variant='frozen_v2',source_asset=str(source/method),
                model=meta.get('model','DA3-LARGE'),reasoning_effort=meta.get('reasoning_effort',''),
                generation_status=result.get('generation_status',result['status']),
                adaptation='local integration' if method in ('viga','procedura') else '',
                surface_mm=None,precision_2mm=None,coverage_2mm=None,f2=None,coverage_5mm=None,
                raw_surface_mm=None,normal_consistency=None)
            if result['status']=='evaluated':
                m=result['rigid_aligned_shape'];row.update(surface_mm=m['symmetric_distance_mm']['mean'],
                    precision_2mm=m['precision_at_2mm'],coverage_2mm=m['recall_at_2mm'],f2=m['fscore_at_2mm'],
                    coverage_5mm=m['recall_at_5mm'],raw_surface_mm=result['raw_first_camera_gauge']['symmetric_distance_mm']['mean'],
                    normal_consistency=m['normal_consistency_unoriented'])
            rows.append(row);print(json.dumps(row),flush=True)
            (a.output/'rows_partial.json').write_text(json.dumps(rows,indent=2))
    report=dict(rows=rows,model_requests=0,manuscript_modified=False,
        scope='Frozen historical matched-input comparison, all three coding methods gpt-5.6-sol medium. Not updated gpt-6-sol mainline results; modality and adapter differences remain.',
        metrics='20k area-uniform samples per mesh, seeds 0/1, triangle distance, rigid alignment only; incomplete exports retain failure status')
    (a.output/'results.json').write_text(json.dumps(report,indent=2))
    with (a.output/'table.csv').open('w') as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)


if __name__=='__main__':main()
