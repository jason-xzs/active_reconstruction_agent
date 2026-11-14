"""Freeze a visually stationary clean-reference group in one metric frame.

Two independently calibrated, stationary cameras must both demonstrate subpixel
target feature motion. No object truth, asset, sensor depth or mesh is read.
"""
from _bootstrap import ROOT
import argparse,copy,json,hashlib,shutil
from pathlib import Path
import cv2,numpy as np
from scipy.spatial.transform import Rotation
from sensing.vision_geometry import transform

from sensing.rgb_correspondence import stationary_evidence


def main():
    parser=argparse.ArgumentParser();parser.add_argument('--source',type=Path,required=True);parser.add_argument('--output',type=Path,required=True)
    parser.add_argument('--all-stationary',action='store_true');a=parser.parse_args();cv2.setNumThreads(4)
    source=a.source.resolve();out=a.output.resolve()
    if json.loads((source/'status.json').read_text())['state']!='completed':raise ValueError('Freeze source first')
    snapshot=json.loads((source/'snapshot.json').read_text());keys={tuple(k) for k in snapshot['clean_reference_keys']}
    records=[json.loads(x) for x in (source/'observations.jsonl').read_text().splitlines() if x.strip()]
    clean=records if a.all_stationary else [r for r in records if (r['step'],r['camera']) in keys]
    steps=sorted({r['step'] for r in clean});first={r['camera']:r for r in clean if r['step']==steps[0]}
    base=next(iter(first.values()));audits=[];accepted_steps={steps[0]};normalized={steps[0]:base}
    for step in steps[1:]:
        checks=[stationary_evidence(first[r['camera']],r) for r in clean if r['step']==step and r['camera'] in first]
        accepted=sum(r['accepted'] for r in checks)>=2
        audits.append({'step':step,'reference_step':base['step'],'checks':checks,'accepted':accepted})
        if accepted:
            accepted_steps.add(step);normalized[step]=base
        elif a.all_stationary:
            first={r['camera']:r for r in clean if r['step']==step};base=next(iter(first.values()))
    out.mkdir(parents=True,exist_ok=False);(out/'vision').mkdir()
    shutil.copy2(source/'vision/initial_geometry.json',out/'vision/initial_geometry.json')
    for r in records:
        if (a.all_stationary or (r['step'],r['camera']) in keys) and r['step'] in accepted_steps:
            base=normalized[r['step']]
            r['original_visual_pose']={k:r[k] for k in ('object_pos_xyz','object_quat_wxyz','object_pose_source')}
            r['object_pos_xyz']=copy.deepcopy(base['object_pos_xyz']);r['object_quat_wxyz']=copy.deepcopy(base['object_quat_wxyz'])
            r['object_pose_source']='visual_static_reference_consensus'
    (out/'observations.jsonl').write_text(''.join(json.dumps(r)+'\n' for r in records))
    snapshot.update(parent_snapshot=str(source),stationary_reference_audit='stationarity.json')
    (out/'snapshot.json').write_text(json.dumps(snapshot,indent=2))
    (out/'status.json').write_text(json.dumps({'state':'completed','scope':'dataset_freeze_only'}))
    (out/'metadata.json').write_text(json.dumps({'episode_status':'completed','scope':'dataset_freeze_only','sensor_mode':'rgb','GT_used':False}))
    report={'method':'two_fixed_cameras_subpixel_target_feature_stationarity','GT_used':False,'sensor_depth_used':False,
        'minimum_independent_cameras':2,'minimum_matches_per_camera':20,'median_motion_limit_px':.35,'p90_motion_limit_px':.8,
        'source_observations_sha256':hashlib.sha256((source/'observations.jsonl').read_bytes()).hexdigest(),
        'normalized_steps':sorted(accepted_steps),'scope':'all_visually_stationary_groups' if a.all_stationary else 'clean_reference_only','reference_step':steps[0],'audits':audits}
    (out/'stationarity.json').write_text(json.dumps(report,indent=2))
    print(json.dumps({'output':str(out),'normalized_steps':len(accepted_steps),'tracked_steps':len(steps),
        'scope':report['scope'],'audit':str(out/'stationarity.json')}),flush=True)


if __name__=='__main__':main()
