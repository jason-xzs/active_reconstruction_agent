"""One entry for the existing frozen-inventory, independent-turntable part review.

Prepare deterministic evidence before a model request; preserve earlier reviews.
"""
from _bootstrap import ROOT
import argparse,hashlib,json,os,shutil,subprocess,sys
from pathlib import Path
from harness.uncalibrated_workspace import BLENDER


def main():
    p=argparse.ArgumentParser(description=__doc__)
    for name in ('partition','inputs','inventory','generation-job','output'):
        p.add_argument('--'+name,type=Path,required=True)
    a=p.parse_args()
    state=json.loads((a.generation_job/'status.json').read_text())['state']
    if state not in ('completed','failed','interrupted','stopped'):raise ValueError('Generation is not terminal')
    for path in [a.partition/'scene.blend',a.partition/'mesh.obj',a.partition/'partition.json',
                 a.inventory/'photo_inventory.json',a.inventory/'photo_inventory_inputs.json',a.inputs/'cameras.json']:
        if not path.is_file():raise ValueError('Missing required frozen evidence: '+str(path))
    out=a.output.resolve();out.mkdir(parents=True,exist_ok=False)
    env=dict(os.environ,LD_LIBRARY_PATH='/share/personal/xiangzishang/omnisugar/envs/isaac/lib',
        PYTHONPATH=str(ROOT/'src')+':'+str(ROOT/'scripts'))
    def run(command,log):
        with (out/log).open('w') as stream:subprocess.run(command,stdout=stream,stderr=stream,check=True,env=env)
    audit=a.partition/'edit_audit.json'
    scene_hash=hashlib.sha256((a.partition/'scene.blend').read_bytes()).hexdigest()
    if not audit.exists():
        run([BLENDER,'--background','--factory-startup','--threads','4','--python-exit-code','1',
            '--python',str(ROOT/'scripts/blender_audit_part_edits.py'),'--','--source',str(a.partition/'scene.blend'),
            '--output',str(audit)],'edit_audit.log')
    if json.loads(audit.read_text())['source_sha256']!=scene_hash:raise ValueError('Stale edit audit')
    run([sys.executable,str(ROOT/'scripts/package_group_turntables.py'),'--partition',str(a.partition),
        '--output',str(out/'turntables')],'turntables.log')
    review=out/'review';review.mkdir()
    for name in ('photo_inventory.json','photo_inventory_inputs.json','photo_inventory_schema.json'):
        if (a.inventory/name).exists():shutil.copy2(a.inventory/name,review/name)
    manifest=dict(source_partition=str(a.partition),source_scene_sha256=scene_hash,
        frozen_inventory_sha256=hashlib.sha256((review/'photo_inventory.json').read_bytes()).hexdigest(),
        evidence_layout='independent_geometry_turntable',new_inventory_model_request=False,
        independent_human_review=False,generation_state=state)
    (out/'manifest.json').write_text(json.dumps(manifest,indent=2))
    run([sys.executable,str(ROOT/'scripts/evaluate_semantic_parts.py'),'--inputs',str(a.inputs),
        '--partition',str(a.partition),'--review-packet',str(out/'turntables'),'--output',str(review),
        '--protocol',str(ROOT/'configs/evaluation/semantic_parts_v2.json'),'--include-detail'],'review.log')
    target_review=json.loads((review/'group_review.json').read_text())
    if any(len(set(row['predicted_groups']))>1 for row in target_review['targets']):
        shutil.copy2(review/'summary.json',review/'summary_before_joint_probes.json')
        run([BLENDER,'--background','--factory-startup','--threads','4','--python-exit-code','1',
            '--python',str(ROOT/'scripts/blender_audit_joint_edits.py'),'--','--source',str(a.partition/'scene.blend'),
            '--review',str(review/'group_review.json'),'--output',str(review/'joint_edit_audit.json')],'joint_edits.log')
        run([sys.executable,str(ROOT/'scripts/evaluate_semantic_parts.py'),'--inputs',str(a.inputs),
            '--partition',str(a.partition),'--review-packet',str(out/'turntables'),'--output',str(review),
            '--protocol',str(ROOT/'configs/evaluation/semantic_parts_v2.json'),'--include-detail','--summarize-only'],'joint_summary.log')


if __name__=='__main__':main()
