"""Exercise finer fusion through the default tool with identical source evidence."""
from _bootstrap import ROOT
import argparse,hashlib,json,shutil
from pathlib import Path
from types import SimpleNamespace
from harness.uncalibrated_workspace import UncalibratedWorkspace
from sensing.uncalibrated_input import load_pose_free


def main():
    p=argparse.ArgumentParser(description=__doc__)
    for name in ('asset','inputs','output'):p.add_argument('--'+name,type=Path,required=True)
    p.add_argument('--voxel-m',type=float,default=.0005);a=p.parse_args()
    a.output.mkdir(parents=True,exist_ok=False);w=UncalibratedWorkspace(a.output,None,fixed_input=True,max_versions=6)
    report=json.loads((a.asset/'report.json').read_text())
    if hashlib.sha256(a.inputs.read_bytes()).hexdigest()!=report['input_manifest_sha256']:raise ValueError('Exact source manifest required')
    seed=w.root/'asset_00';shutil.copytree(a.asset,seed)
    (seed/'source_inputs.json').write_bytes(a.inputs.read_bytes())
    (w.root/'inputs.json').write_bytes(a.inputs.read_bytes());w.records=load_pose_free(a.inputs)['records']
    w.latest=seed;w.versions=1;agent=SimpleNamespace(latest_asset=seed,asset_rounds=1)
    reply=w.handle('reconstruct',dict(voxel_m=a.voxel_m),agent)
    inspection=w.handle('inspect_asset',{},agent);actual=json.loads((w.latest/'report.json').read_text())
    if actual['T_reference_camera']!=report['T_reference_camera'] or actual['fused_view_ids']!=report['fused_view_ids']:
        raise ValueError('Resolution replay unexpectedly changed poses')
    if actual['surface_fusion_parameters']['voxel_m']!=a.voxel_m:raise ValueError('Requested resolution was ignored')
    duplicate_rejected=False
    try:w.handle('reconstruct',dict(voxel_m=a.voxel_m),agent)
    except ValueError as exc:
        if 'Unchanged evidence already reconstructed' not in str(exc):raise
        duplicate_rejected=True
    if not duplicate_rejected:raise ValueError('Repeated identical refinement was not rejected')
    result=dict(asset=str(w.latest),tool_reply=reply,inspection_resolution=inspection['surface_fusion_parameters'],
        inspection_images=len(inspection.get('_images',[])),poses_unchanged=True,duplicate_rejected=True,
        vertices_before=report['vertices'],vertices_after=actual['vertices'],model_requests=0,GT_used=False,
        candidate_selected=False,scope='Tool execution and current evidence delivery; no quality acceptance or GT selection')
    (a.output/'result.json').write_text(json.dumps(result,indent=2));print(json.dumps(result),flush=True)


if __name__=='__main__':main()
