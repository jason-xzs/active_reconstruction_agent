"""Controlled developer replay through the real workspace, with frozen old poses."""
from _bootstrap import ROOT
import argparse
import json
from pathlib import Path
import shutil
from types import SimpleNamespace

from harness.capture_depth import load_evidence
from harness.uncalibrated_workspace import UncalibratedWorkspace


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--case',type=Path,required=True);p.add_argument('--output',type=Path,required=True)
    p.add_argument('--far-m',type=float,required=True);a=p.parse_args()
    out=a.output.resolve();out.mkdir(parents=True,exist_ok=False)
    old=Path(json.loads((a.case/'ours/metadata.json').read_text())['selected_asset'])
    w=UncalibratedWorkspace(out,None,fixed_input=True,max_versions=1)
    source=old/'source_inputs.json';w.records=json.loads(source.read_text())['records'];w.latest=old
    shutil.copy2(source,w.root/'inputs.json');agent=SimpleNamespace();calls=[]
    for record in w.records:
        inspected=w.handle('inspect_capture_depth',dict(view_id=record['id']),agent)
        calls.append(dict(tool='inspect_capture_depth',result={k:v for k,v in inspected.items() if k!='_images'}))
        _,z,mask,valid=load_evidence(record)
        if not (mask & (z>a.far_m)).any():continue
        args=dict(view_id=record['id'],near_m=.02,far_m=a.far_m,
            reason='Controlled developer diagnostic: discard only the far depth tail visible behind openings; bounds chosen from source RGB/depth, no GT. This is not an autonomous model decision.')
        result=w.handle('filter_capture_depth',args,agent)
        calls.append(dict(tool='filter_capture_depth',args=args,result={k:v for k,v in result.items() if k!='_images'}))
    (out/'tool_replay.json').write_text(json.dumps(calls,indent=2))
    w.handle('reconstruct',{},agent)
    review=w.handle('inspect_asset',{},agent)
    (out/'frozen_prediction.json').write_text(json.dumps(dict(selected_asset=str(w.latest),GT_read=False,
        model_calls=0,autonomous=False,default_workspace_executor_used=True,far_m=a.far_m,
        input_photos_unchanged=True,poses_unchanged=True,inspection_saved=(w.latest/'inspection.json').is_file()),indent=2))
    # Ground truth becomes available only after the above prediction is frozen.
    evaluation=out/'evaluation';evaluation.mkdir();shutil.copy2(a.case/'source_selection.json',evaluation/'source_selection.json')
    (evaluation/'estimated_tsdf').symlink_to(w.latest,target_is_directory=True)
    from evaluate_uncalibrated_benchmark import evaluate
    metric=evaluate(evaluation,'estimated_tsdf',20000)
    (evaluation/'result.json').write_text(json.dumps(metric,indent=2))
    print(json.dumps(dict(object=a.case.name,result=metric['rigid_aligned_shape'])))


if __name__=='__main__':main()
