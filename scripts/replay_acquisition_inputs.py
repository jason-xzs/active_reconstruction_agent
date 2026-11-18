"""Replay the actual default build tool after repairing seed provenance only.

Offline integration validation, not a replacement physical episode or score.
Original photos, masks, inputs, failures and source snapshots remain unchanged.
"""
from _bootstrap import ROOT
import argparse,hashlib,json,shutil
from pathlib import Path
from types import SimpleNamespace
from harness.uncalibrated_workspace import UncalibratedWorkspace
from runtime.acquisition_fixture import install_seed_observations
from sensing.uncalibrated_input import load_pose_free


def main():
    p=argparse.ArgumentParser(description=__doc__)
    for name in ('episode','fixture','output'):p.add_argument('--'+name,type=Path,required=True)
    a=p.parse_args();episode=a.episode.resolve();out=a.output.resolve()
    if not json.loads((episode/'robot_exit.json').read_text())['process_wait_completed']:
        raise ValueError('Wait for the original physical process to exit')
    fixture=json.loads(a.fixture.read_text());old=load_pose_free(episode/'unknown_workspace/inputs.json')
    for original in fixture['seed_records']:
        old_seed=next(r for r in old['records'] if Path(r['rgb']).name=='seed_'+original['source_camera']+'.png')
        for key in ('rgb','depth_npy','mask_npy'):
            if hashlib.sha256(Path(old_seed[key]).read_bytes()).hexdigest()!=fixture['seed_file_sha256'][original[key]]:
                raise ValueError('Original episode seed differs from the declared source prefix')
    out.mkdir(parents=True,exist_ok=False)
    for name in ('sensor_views','evaluation'):(out/name).mkdir()
    shutil.copy2(__file__,out/'replay_source.py')
    workspace=UncalibratedWorkspace(out,None,fixed_input=True)
    seeds=install_seed_observations(fixture,workspace,out,SimpleNamespace(directory=out/'evaluation'))
    workspace.records=seeds+old['records'][2:]
    (workspace.root/'inputs.json').write_text(json.dumps(dict(camera_extrinsics='unknown',records=workspace.records),indent=2))
    load_pose_free(workspace.root/'inputs.json')
    proof=dict(artifact_role='offline_saved_input_integration_replay',physical_episode=str(episode),
        changed='Only restore seed mask-source provenance from original segmentation results; sensor bytes and all later measurements are unchanged',
        seed_provenance=fixture['seed_mask_provenance'],robot_retested=False,quality_accepted=False)
    (out/'protocol.json').write_text(json.dumps(proof,indent=2))
    agent=SimpleNamespace(purpose='reconstruction',observation={'task_stage':'fixed_reconstruction'},latest_asset=None,asset_rounds=0)
    result=workspace.handle('reconstruct',{},agent)
    inspection=workspace.handle('inspect_asset',{},agent)
    proof.update(default_build_tool_completed=True,latest_asset=str(workspace.latest),
        inspection_images=len(inspection.get('_images',[])),fused_view_ids=inspection['fused_view_ids'],
        asset_uses_latest_inputs=workspace.inputs_current())
    (out/'result.json').write_text(json.dumps(proof,indent=2));print(json.dumps(proof))


if __name__=='__main__':main()
