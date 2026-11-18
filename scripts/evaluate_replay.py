"""Evaluate a finished static model replay; never feeds reference data online."""
from _bootstrap import ROOT
import argparse,hashlib,json,subprocess,sys
from pathlib import Path
import trimesh
from reconstruction import chamfer_and_fscore
from evaluate_canonical import evaluate
from evaluate_triangle_distance import metrics as triangle_metrics
from audit_source_integrity import audit
from summarize_api_cost import summarize


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--run',type=Path,required=True);parser.add_argument('--reference-run',type=Path,required=True)
    a=parser.parse_args();run=a.run.resolve();reference=a.reference_run.resolve()
    meta=json.loads((run/'metadata.json').read_text())
    if meta.get('episode_status')!='completed' or json.loads((run/'status.json').read_text()).get('state')!='completed':
        raise ValueError('Static generation must be complete')
    if json.loads((reference/'status.json').read_text()).get('state') not in ('completed','failed','stopped'):
        raise ValueError('Reference episode must have ended')
    integrity=audit(run)
    if not integrity['all_launch_files_unchanged']:raise ValueError('Executed-source audit failed')
    summarize(run)
    pred=trimesh.load(run/'mesh.ply',force='mesh',process=False)
    gt=trimesh.load(reference/'gt_mesh.ply',force='mesh',process=False)
    result=chamfer_and_fscore(pred,gt)
    (run/'metrics.json').write_text(json.dumps(result,indent=2))
    auxiliary=triangle_metrics(pred,gt)
    auxiliary['mesh_sha256']={'prediction':hashlib.sha256((run/'mesh.ply').read_bytes()).hexdigest(),
        'reference':hashlib.sha256((reference/'gt_mesh.ply').read_bytes()).hexdigest()}
    (run/'triangle_surface_metrics.json').write_text(json.dumps(auxiliary,indent=2))
    evaluate(run,reference)
    subprocess.run([sys.executable,str(ROOT/'scripts/evaluate_lpips.py'),'--runs',str(run)],check=True)
    report={'generation_completed_before_evaluation':True,'reference_run':str(reference),
        'source_static_cycle':meta['source'],'GT_read_for_generation':False,'GT_read_for_evaluation':True,
        'method_scope':meta['scope'],'prediction_sha256':auxiliary['mesh_sha256']['prediction'],
        'evaluator_sha256':hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
        'online_feedback_allowed':False,'quality_pass':None}
    (run/'evaluation_provenance.json').write_text(json.dumps(report,indent=2))
    print(json.dumps({'run':str(run),'CD_mm':result['chamfer_mean_m']*1000,'F2':result['fscore_at_2mm'],
        'F5':result['fscore_at_5mm'],'visual_review_required':True}),flush=True)


if __name__=='__main__':main()
