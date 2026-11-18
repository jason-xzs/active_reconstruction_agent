"""Replay original capture masks under one backend after a valid physical pair.

This separates downstream correction histories from acquired evidence. Capture
masks still originate from agent-selected image prompts, not evaluator masks.
"""
from _bootstrap import ROOT
import argparse,hashlib,json,os
from pathlib import Path
from types import SimpleNamespace
from harness.uncalibrated_workspace import UncalibratedWorkspace,PYTHON


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--episode',type=Path,required=True)
    p.add_argument('--output',type=Path,required=True)
    p.add_argument('--device',default='cuda:2')
    a=p.parse_args();source=a.episode.resolve();out=a.output.resolve()
    if not json.loads((source/'robot_exit.json').read_text())['process_wait_completed']:
        raise ValueError('Wait for physical completion')
    out.mkdir(parents=True,exist_ok=False)
    inputs=json.loads((source/'unknown_workspace/inputs.json').read_text())
    original={}
    for f in sorted((source/'unknown_workspace').glob('capture_[0-9][0-9].json')):
        for row in json.loads(f.read_text())['views']:
            if row['rgb'] in original:raise ValueError('Ambiguous original capture')
            original[row['rgb']]=row['mask_npy']
    for row in inputs['records']:row['mask_npy']=original[row['rgb']]
    hashes={row[k]:hashlib.sha256(Path(row[k]).read_bytes()).hexdigest()
        for row in inputs['records'] for k in ('rgb','depth_npy','mask_npy')}
    code={str(f.relative_to(ROOT)):hashlib.sha256(f.read_bytes()).hexdigest()
        for base in ('src','scripts') for f in (ROOT/base).rglob('*.py')}
    protocol=dict(source_episode=str(source),inputs_sha256=hashes,code_sha256=code,
        GT_online=False,condition='original_capture_masks_common_backend',
        scope='Offline acquisition-evidence comparison without subsequent mask revisions or mesh edits. Original masks still use agent-selected image prompts. Does not replace physical final outputs.')
    (out/'protocol.json').write_text(json.dumps(protocol,indent=2))
    os.environ['PERCEPTION_DEVICE']=a.device
    workspace=UncalibratedWorkspace(out,None,fixed_input=True)
    workspace.records=inputs['records'];manifest=workspace.root/'inputs.json'
    manifest.write_text(json.dumps(inputs,indent=2))
    workspace.handle('reconstruct',{},SimpleNamespace(latest_asset=None,asset_rounds=0))
    workspace.run([PYTHON,str(ROOT/'scripts/evaluate_unknown_robot.py'),'--episode',str(source),
        '--asset',str(workspace.latest),'--inputs',str(manifest),'--offline-replay',
        '--output',str(out/'evaluation.json')],out/'evaluation.log')
    result=json.loads((out/'evaluation.json').read_text());metric=result['rigid_aligned_shape']
    summary=dict(mean_distance_mm=metric['symmetric_distance_mm']['mean'],F2=metric['fscore_at_2mm'],
        fused_cameras=result['fused_sensor_views'],asset=str(workspace.latest))
    (out/'result.json').write_text(json.dumps(summary,indent=2));print(json.dumps(summary))


if __name__=='__main__':main()
