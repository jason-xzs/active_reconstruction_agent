"""Repair frozen clean RGB masks through the same API agent, without GT input."""
from _bootstrap import ROOT
import argparse, hashlib, json, shutil, subprocess, sys
from pathlib import Path
import numpy as np
from PIL import Image
from sensing.visual_perception import ImagePerception


def main():
    p=argparse.ArgumentParser();p.add_argument('--source',type=Path,required=True)
    p.add_argument('--output',type=Path,required=True);p.add_argument('--target',required=True)
    p.add_argument('--frozen-child',action='store_true',help=argparse.SUPPRESS)
    a=p.parse_args();source=a.source.resolve();out=a.output.resolve()
    if json.loads((source/'status.json').read_text())['state']!='completed':raise ValueError('Freeze source first')
    if not a.frozen_child:
        out.mkdir(parents=True,exist_ok=False)
        from preflight_runner import snapshot_source
        command=[sys.executable,str(ROOT/'scripts/review_rgb_masks.py'),'--source',str(source),'--output',str(out),
            '--target',a.target,'--frozen-child']
        code_root,command=snapshot_source(out,command)
        child=subprocess.run(command,cwd=code_root)
        if child.returncode:
            (out/'status.json').write_text(json.dumps({'state':'failed','exit_code':child.returncode}))
        raise SystemExit(child.returncode)
    snapshot=json.loads((source/'snapshot.json').read_text());keys={tuple(k) for k in snapshot['clean_reference_keys']}
    records=[json.loads(x) for x in (source/'observations.jsonl').read_text().splitlines() if x.strip()]
    (out/'vision/masks').mkdir(parents=True)
    (out/'status.json').write_text(json.dumps({'state':'running','scope':'RGB-only mask review'}))
    shutil.copy2(source/'vision/initial_geometry.json',out/'vision/initial_geometry.json')
    engine=ImagePerception(out,'rgb',a.target);audits=[]
    for step in sorted({step for step,camera in keys}):
        group=[r for r in records if r['step']==step and (step,r['camera']) in keys]
        masks=[np.load(r['mask_npy']).astype(bool) for r in group]
        grounding=engine.ground(group,review_masks=masks)
        for r,old in zip(group,masks):
            rgb=np.asarray(Image.open(r['rgb']).convert('RGB'))
            mask,score=engine.segment(r,rgb,None,grounding[r['camera']])
            if mask.sum()<40:raise ValueError('Reviewed mask did not satisfy visible-part anchors')
            path=out/'vision/masks'/f"{step:06d}_{r['camera']}.npy";np.save(path,mask)
            audits.append({'step':step,'camera':r['camera'],'added_pixels':int((mask&~old).sum()),'removed_pixels':int((old&~mask).sum()),
                'original_mask':r['mask_npy'],'reviewed_mask':str(path),'segmentation_score':score,
                'rgb_sha256':hashlib.sha256(Path(r['rgb']).read_bytes()).hexdigest(),
                'original_mask_sha256':hashlib.sha256(Path(r['mask_npy']).read_bytes()).hexdigest(),
                'reviewed_mask_sha256':hashlib.sha256(path.read_bytes()).hexdigest()})
            r.update(mask_npy=str(path),mask_source='SAM2.1_RGB_prediction_API_reviewed',segmentation_score=score,
                occluded_by_robot=grounding[r['camera']]['occluded_by_robot'])
    data=''.join(json.dumps(r)+'\n' for r in records);(out/'observations.jsonl').write_text(data)
    from sensing.clean_reference_selection import clean_reference_keys
    clean_keys,clean_audit=clean_reference_keys([r for r in records if (r['step'],r['camera']) in keys],out/'vision')
    (out/'clean_reference_audit.json').write_text(json.dumps(clean_audit,indent=2))
    snapshot.update(parent_snapshot=str(source),mask_review='mask_review.json',clean_reference_keys=clean_keys,observations_sha256=hashlib.sha256(data.encode()).hexdigest())
    (out/'snapshot.json').write_text(json.dumps(snapshot,indent=2))
    (out/'status.json').write_text(json.dumps({'state':'completed','scope':'dataset_freeze_only'}))
    report={'method':'API RGB versus predicted mask review, then SAM2 with corrected anchors','api_calls':engine.calls,
        'GT_read':False,'sensor_depth_used':False,'rows':audits,'geometry_envelope_reestimated':False}
    (out/'mask_review.json').write_text(json.dumps(report,indent=2));print(json.dumps(report),flush=True)


if __name__=='__main__':main()
