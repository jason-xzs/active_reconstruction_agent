"""Finish real multi-group edit probes using an existing review, without another model call."""
from _bootstrap import ROOT
import argparse,hashlib,json,os,shutil,subprocess
from pathlib import Path
from evaluate_semantic_parts import summarize_targets
from harness.uncalibrated_workspace import BLENDER


def complete(partition,summary):
    partition=Path(partition);summary=Path(summary);review=summary.parent
    original=json.loads(summary.read_text());inventory=json.loads((review/'photo_inventory.json').read_text())
    verdict=json.loads((review/'group_review.json').read_text());audit=json.loads((partition/'edit_audit.json').read_text())
    if audit['source_sha256']!=hashlib.sha256((partition/'scene.blend').read_bytes()).hexdigest():raise ValueError('Scene changed after edit probes')
    needs_joint=any(len(set(r['predicted_groups']))>1 for r in verdict['targets'])
    output=review/'joint_edit_audit.json'
    if needs_joint and not output.exists():
        with (review/'joint_edit_probe.log').open('w') as log:subprocess.run([BLENDER,'--background','--factory-startup','--threads','4','--python-exit-code','1',
            '--python',str(ROOT/'scripts/blender_audit_joint_edits.py'),'--','--source',str(partition/'scene.blend'),
            '--review',str(review/'group_review.json'),'--output',str(output)],stdout=log,stderr=log,check=True,
            env=dict(os.environ,LD_LIBRARY_PATH='/share/personal/xiangzishang/omnisugar/envs/isaac/lib'))
    if needs_joint:
        joint=json.loads(output.read_text())
        if joint['source_sha256']!=audit['source_sha256'] or joint['review_sha256']!=hashlib.sha256((review/'group_review.json').read_bytes()).hexdigest():raise ValueError('Joint probe source changed')
        audit['joint_results']=joint['joint_results']
    updated={**original,**summarize_targets(inventory,verdict,audit)}
    updated.update(additional_model_calls_for_joint_probes=0)
    if needs_joint:updated['joint_edit_probe_sha256']=hashlib.sha256(output.read_bytes()).hexdigest()
    backup=review/'summary_before_joint_probes.json'
    if not backup.exists():shutil.copy2(summary,backup)
    summary.write_text(json.dumps(updated,indent=2));return updated


def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--partition',type=Path,required=True);p.add_argument('--summary',type=Path,required=True);a=p.parse_args()
    data=complete(a.partition.resolve(),a.summary.resolve());print(json.dumps({k:data[k] for k in ['required_semantic_units','supported_required_units','correct_unit_with_four_individual_edit_probes']}))


if __name__=='__main__':main()
