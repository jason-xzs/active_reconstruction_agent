"""Build declared sensor-only inputs through the default tool, without a model.

All completed candidates are retained. A recovery proposal remains provisional;
this replay never selects a candidate from evaluation ground truth.
"""
from _bootstrap import ROOT
import argparse, hashlib, json, os, time
from pathlib import Path
from types import SimpleNamespace
from harness.uncalibrated_workspace import UncalibratedWorkspace
from sensing.uncalibrated_input import load_pose_free


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--inputs',type=Path,required=True)
    p.add_argument('--output',type=Path,required=True)
    p.add_argument('--device',default='cuda:0')
    a=p.parse_args();data=load_pose_free(a.inputs);out=a.output.resolve()
    out.mkdir(parents=True,exist_ok=False)
    os.environ['PERCEPTION_DEVICE']=a.device
    protocol=dict(condition='fixed_sensor_inputs_automatic_backend',model_requests=0,
        input_manifest_sha256=hashlib.sha256(a.inputs.read_bytes()).hexdigest(),
        source_inputs=str(a.inputs.resolve()),input_count=len(data['records']),
        GT_online=False,robot_trial=False,candidate_selection='backend provisional proposal; no model or GT selection')
    (out/'protocol.json').write_text(json.dumps(protocol,indent=2))
    start=time.monotonic();workspace=UncalibratedWorkspace(out,None,fixed_input=True)
    workspace.records=data['records'];manifest=workspace.root/'inputs.json'
    manifest.write_text(json.dumps(data,indent=2))
    result=dict(status='running',**protocol)
    try:
        workspace.handle('reconstruct',{},SimpleNamespace(latest_asset=None,asset_rounds=0))
        result.update(status='completed',latest_asset=str(workspace.latest),
            candidates=workspace.available_assets(),
            pending_candidate_comparison=workspace.pending_candidate_comparison)
    except Exception as exc:
        result.update(status='failed',error=f'{type(exc).__name__}: {exc}')
        raise
    finally:
        result['wall_time_s']=time.monotonic()-start
        (out/'result.json').write_text(json.dumps(result,indent=2))
        print(json.dumps(result),flush=True)


if __name__=='__main__':main()
