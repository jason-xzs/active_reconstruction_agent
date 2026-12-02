"""Freeze-checked geometry evaluation of Agent construction from raw observations."""
from _bootstrap import ROOT
import argparse,hashlib,json,shutil
from pathlib import Path
from evaluate_uncalibrated_benchmark import evaluate
from measurement_reference import measurement_candidates


def main():
    p=argparse.ArgumentParser();p.add_argument('--run',type=Path,required=True)
    p.add_argument('--job',type=Path,required=True);p.add_argument('--benchmark',type=Path,required=True)
    p.add_argument('--object',required=True);p.add_argument('--output',type=Path,required=True)
    a=p.parse_args();run=a.run.resolve();state=json.loads((a.job/'status.json').read_text())
    if state['state'] not in ('completed','failed','interrupted','stopped'):raise ValueError('Generation is still running')
    meta=json.loads((run/'metadata.json').read_text())
    if meta['episode_status'] not in ('completed','failed','incomplete'):raise ValueError('No terminal model metadata')
    if not meta['selected_asset']:raise ValueError('No exported candidate')
    source=a.benchmark.resolve()/a.object
    raw=json.loads((run/'raw_input_audit.json').read_text())['raw_observations']
    records=json.loads((source/'sensor_inputs/inputs.json').read_text())['records']
    expected=[dict(id=r['id'],rgb_sha256=hashlib.sha256(Path(r['rgb']).read_bytes()).hexdigest(),
        depth_sha256=hashlib.sha256(Path(r['depth_npy']).read_bytes()).hexdigest(),intrinsics=r['intrinsics']) for r in records]
    if raw!=expected:raise ValueError('Raw observation identity differs from declared benchmark')
    out=a.output.resolve();out.mkdir(parents=True,exist_ok=False)
    shutil.copy2(source/'source_selection.json',out/'source_selection.json')
    measured=measurement_candidates(run/'unknown_workspace')
    if not measured and meta.get('construction_mode')!='program':raise ValueError('No completed in-run measurement reference')
    if measured:(out/'estimated_tsdf').symlink_to(measured[-1],target_is_directory=True)
    (out/'codex').symlink_to(run,target_is_directory=True)
    results={method:evaluate(out,method,20000) for method in (('estimated_tsdf','codex') if measured else ('codex',))}
    rows=[]
    for method,result in results.items():
        if result['status']!='evaluated':raise ValueError(result)
        metric=result['rigid_aligned_shape']
        rows.append(dict(method='measurement_reference' if method=='estimated_tsdf' else 'agent_selected_asset',
            asset_kind='measurement' if method=='estimated_tsdf' else 'authored_parts' if meta['selected_asset_agent_authored_parts'] else 'retained_measurement_or_partition',
            surface_mm=metric['symmetric_distance_mm']['mean'],precision_2mm=metric['precision_at_2mm'],
            coverage_2mm=metric['recall_at_2mm'],f2=metric['fscore_at_2mm']))
    from sensing.uncalibrated_input import verified_mask_source
    observed=json.loads((run/'unknown_workspace/inputs.json').read_text())['records']
    segmented=[r['id'] for r in observed if verified_mask_source(r.get('mask_source'))]
    summary=dict(object=a.object,rows=rows,selected_agent_authored_parts=meta['selected_asset_agent_authored_parts'],
        source_RGBD_identical=True,GT_only_after_prediction_termination=True,scale_fit=False,
        input_segmentation_performed_inside_run=bool(segmented),segmented_view_ids=segmented,robot_acquisition=False,
        modeling_elapsed_s=meta['modeling_elapsed_s'],full_asset_accepted=None)
    summary['construction_mode']=meta.get('construction_mode','measured')
    summary['measurement_reference']=str(measured[-1]) if measured else None
    summary['measurement_reference_selection']='Last completed sensor reconstruction, excluding partitions and Blender edits; never selected by GT score.' if measured else 'No measured mesh in this program-generated geometry comparison.'
    (out/'summary.json').write_text(json.dumps(summary,indent=2));print(json.dumps(summary))


if __name__=='__main__':main()
