"""Measure saved chronological robot outputs after the simulator has exited; never rerun generation."""
from _bootstrap import ROOT
import argparse,hashlib,json,os,subprocess,sys
from pathlib import Path
from measurement_reference import measurement_candidates


def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--episode',type=Path,required=True);a=p.parse_args()
    episode=a.episode.resolve()
    if not json.loads((episode/'robot_exit.json').read_text())['process_wait_completed']:raise ValueError('Robot is still active')
    summary=json.loads((episode/'harness/summary.json').read_text());selected=Path(summary['latest_asset'])
    workspace=episode/'unknown_workspace';latest=json.loads((workspace/'inputs.json').read_text())['records']
    assets=measurement_candidates(workspace)
    if selected not in assets:assets.append(selected)
    out=episode/'evaluation/stages';out.mkdir(exist_ok=True);rows=[]
    env=dict(os.environ,LD_LIBRARY_PATH='/share/personal/xiangzishang/omnisugar/envs/isaac/lib')
    for asset in assets:
        frozen=asset/'source_inputs.json';inputs=json.loads(frozen.read_text());report=json.loads((asset/'report.json').read_text())
        if report['input_manifest_sha256']!=hashlib.sha256(frozen.read_bytes()).hexdigest():raise ValueError('Saved asset input snapshot changed')
        count=len(inputs['records']);target=out/(asset.name+'.json')
        if not target.exists():
            command=[sys.executable,str(ROOT/'scripts/evaluate_unknown_robot.py'),'--episode',str(episode),'--asset',str(asset),
                '--inputs',str(frozen),'--offline-replay','--output',str(target)]
            if count<len(latest):command.append('--prefix-replay')
            with (out/(asset.name+'.log')).open('w') as log:subprocess.run(command,env=env,stdout=log,stderr=log,check=True)
        value=json.loads(target.read_text())
        if value['prediction_sha256']!=hashlib.sha256((asset/'candidate.ply').read_bytes()).hexdigest():raise ValueError('Saved asset changed after evaluation')
        metric=value['rigid_aligned_shape']
        rows.append(dict(asset=str(asset),selected_final=asset==selected,saved_views=count,
            fused_views=len(report['fused_view_ids']),fused_cameras=value['fused_sensor_views'],
            kind='authored_parts' if (asset/'construction.json').exists() else 'measurement_pose_recovery' if 'pose_recovery' in asset.name else 'measurement_default',
            source_inputs_sha256=hashlib.sha256(frozen.read_bytes()).hexdigest(),
            surface_mm=metric['symmetric_distance_mm']['mean'],f2=metric['fscore_at_2mm'],f5=metric['fscore_at_5mm'],
            coverage_2mm=metric['recall_at_2mm']))
    result=dict(state='completed',rows=rows,model_calls=0,backend_reconstructions=0,
        GT_read_only_after_robot_exit=True,scope='Earlier actual saved robot assets evaluated offline on their own unchanged capture prefix. No synthetic one-photo start, no GT feedback, no candidate selection by score. Individual evaluator files retain the legacy offline-replay label because they use historical input manifests.')
    (episode/'evaluation/history.json').write_text(json.dumps(result,indent=2));print(json.dumps(result))


if __name__=='__main__':main()
