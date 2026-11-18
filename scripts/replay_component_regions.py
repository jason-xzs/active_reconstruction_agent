"""Replay one recorded agent component proposal through the default tool."""
from _bootstrap import ROOT
import argparse, hashlib, json
from pathlib import Path
from types import SimpleNamespace
from harness.uncalibrated_workspace import UncalibratedWorkspace, BLENDER
from sensing.uncalibrated_input import load_pose_free


def main():
    p=argparse.ArgumentParser(description=__doc__)
    for name in ('asset','inputs','proposal','output'):p.add_argument('--'+name,type=Path,required=True)
    a=p.parse_args();a.output.mkdir(parents=True,exist_ok=False)
    report=json.loads((a.asset/'report.json').read_text())
    if hashlib.sha256(a.inputs.read_bytes()).hexdigest()!=report['input_manifest_sha256']:
        raise ValueError('Replay requires the exact original input manifest')
    workspace=UncalibratedWorkspace(a.output,None,fixed_input=True)
    workspace.records=load_pose_free(a.inputs)['records']
    (workspace.root/'inputs.json').write_bytes(a.inputs.read_bytes())
    workspace.latest=a.asset.resolve();workspace.versions=1
    agent=SimpleNamespace(latest_asset=workspace.latest,asset_rounds=1)
    reply=workspace.handle('group_components',json.loads(a.proposal.read_text()),agent)
    names=reply['reviewable_component_names'][:4]
    reviewed=workspace.handle('inspect_components',dict(component_names=names),agent)
    workspace.run([BLENDER,'--background','--factory-startup','--threads','4','--python',
        str(ROOT/'scripts/blender_audit_part_edits.py'),'--','--source',str(workspace.latest/'scene.blend'),
        '--output',str(workspace.latest/'edit_audit.json')],workspace.latest/'edit_audit.log')
    result=dict(asset=str(workspace.latest),group_tool_reply=reply,component_review_names=names,
        delivered_review_images=len(reviewed.get('_images',[])),proposal_sha256=hashlib.sha256(a.proposal.read_bytes()).hexdigest(),
        model_subcalls=0,GT_read=False,scope='Default tool execution and evidence delivery; not semantic acceptance')
    (a.output/'result.json').write_text(json.dumps(result,indent=2));print(json.dumps(result),flush=True)


if __name__=='__main__':main()
