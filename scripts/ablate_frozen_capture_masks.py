"""Isolate retained agent mask corrections on exactly the same acquired RGB-D.

This is a conditional backend ablation, not a rerun of robot decisions with the
mask tool disabled. Both conditions use the default reconstruction/recovery.
"""
from _bootstrap import ROOT
import argparse,hashlib,json,os,shutil
from pathlib import Path
from types import SimpleNamespace
from harness.uncalibrated_workspace import UncalibratedWorkspace,PYTHON


def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--episode',type=Path,required=True)
    p.add_argument('--output',type=Path,required=True);p.add_argument('--device',default='cuda:2');a=p.parse_args()
    source=a.episode.resolve();out=a.output.resolve();out.mkdir(parents=True,exist_ok=False)
    if not json.loads((source/'robot_exit.json').read_text())['process_wait_completed']:raise ValueError('Episode is still active')
    data=json.loads((source/'unknown_workspace/inputs.json').read_text())
    captures={}
    for f in sorted((source/'unknown_workspace').glob('capture_[0-9][0-9].json')):
        for r in json.loads(f.read_text())['views']:
            if r['rgb'] in captures:raise ValueError('Ambiguous original capture')
            captures[r['rgb']]=r
    original=json.loads(json.dumps(data))
    for r in original['records']:r['mask_npy']=captures[r['rgb']]['mask_npy']
    hashes={r[k]:hashlib.sha256(Path(r[k]).read_bytes()).hexdigest() for r in data['records'] for k in ('rgb','depth_npy')}
    code={str(f.relative_to(ROOT)):hashlib.sha256(f.read_bytes()).hexdigest() for base in ('src','scripts') for f in (ROOT/base).rglob('*.py')}
    changed=sum(hashlib.sha256(Path(x['mask_npy']).read_bytes()).digest()!=hashlib.sha256(Path(y['mask_npy']).read_bytes()).digest() for x,y in zip(data['records'],original['records']))
    protocol=dict(source_episode=str(source),same_acquired_RGBD_sha256=hashes,changed_masks=changed,
        code_sha256=code,conditions=['original_capture_masks','retained_agent_revised_masks'],GT_online=False,
        endpoint='rigid aligned triangle distance and F2; fused camera counts; preserve raw gauge metrics',
        scope='Single-object fixed-photo mask correction ablation. Observations and source are shared; pose estimates may change as a causal result of masks. Not a full robot mask-tool on/off policy trial.')
    (out/'protocol.json').write_text(json.dumps(protocol,indent=2))
    os.environ['PERCEPTION_DEVICE']=a.device
    results=[]
    for name,inputs in [('original_capture_masks',original),('retained_agent_revised_masks',data)]:
        folder=out/name;folder.mkdir();workspace=UncalibratedWorkspace(folder,None,fixed_input=True)
        workspace.records=inputs['records'];manifest=workspace.root/'inputs.json';manifest.write_text(json.dumps(inputs,indent=2))
        agent=SimpleNamespace(latest_asset=None,asset_rounds=0)
        workspace.handle('reconstruct',{},agent)
        workspace.run([PYTHON,str(ROOT/'scripts/evaluate_unknown_robot.py'),'--episode',str(source),'--asset',str(workspace.latest),
            '--inputs',str(manifest),'--offline-replay','--output',str(folder/'evaluation.json')],folder/'evaluation.log')
        r=json.loads((folder/'evaluation.json').read_text());metric=r['rigid_aligned_shape']
        results.append(dict(condition=name,asset=str(workspace.latest),mean_distance_mm=metric['symmetric_distance_mm']['mean'],
            F2=metric['fscore_at_2mm'],fused_cameras=r['fused_sensor_views']))
        (out/'results.json').write_text(json.dumps(dict(protocol=str(out/'protocol.json'),results=results),indent=2))
    if hashes!={p:hashlib.sha256(Path(p).read_bytes()).hexdigest() for p in hashes}:raise RuntimeError('Sensor evidence changed')
    print(json.dumps(results))


if __name__=='__main__':main()
