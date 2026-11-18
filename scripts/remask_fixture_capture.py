"""Repair a static fixture's foreground from its recorded measured center.

Raw RGB, depth, calibration, timestamps and metric frame remain identical.
Reference geometry is copied only as an opaque evaluation file after masks
are frozen; it is never loaded by the masking or reconstruction code.
"""
from _bootstrap import ROOT
import argparse,hashlib,json,shutil
from pathlib import Path
import numpy as np
from PIL import Image,ImageDraw
from reconstruction import load_observations
from sensing.single_rgbd import foreground


def remask(source,output):
    source=Path(source).resolve();out=Path(output).resolve()
    meta=json.loads((source/'metadata.json').read_text())
    if meta.get('method')!='single_virtual_camera_static_fixture' or meta.get('episode_status')!='completed':
        raise ValueError('Only ended calibrated static fixture captures may be remasked here')
    records=load_observations(source/'observations.jsonl')
    if any(r.get('object_pose_source')!='calibrated_static_workspace_frame' or not r.get('static_scene_assumed') for r in records):
        raise ValueError('Measured static calibration required, never a simulator target pose')
    out.mkdir(parents=True,exist_ok=False);(out/'masks').mkdir()
    rows=[];replayed=[]
    sheet=Image.new('RGB',(768,len(records)*280),'white');draw=ImageDraw.Draw(sheet)
    for i,record in enumerate(records):
        r=dict(record);rgb=np.asarray(Image.open(r['rgb']).convert('RGB'));depth=np.load(r['depth_npy'])
        old=np.load(r['mask_npy']).astype(bool)
        mask=foreground(r,rgb,depth,center=np.asarray(r['object_pos_xyz']))
        destination=out/'masks'/f'{i}.npy';np.save(destination,mask)
        r.update(mask_npy=str(destination),mask_source='Measured-center depth foreground; replay repair of bootstrap workspace crop',
            foreground_center_source='Previously recorded static measured center, no target GT pose')
        replayed.append(r)
        rows.append(dict(step=r['step'],camera=r['camera'],old_pixels=int(old.sum()),new_pixels=int(mask.sum()),
            restored_pixels=int((mask&~old).sum()),removed_pixels=int((old&~mask).sum()),
            old_mask_sha256=hashlib.sha256(Path(record['mask_npy']).read_bytes()).hexdigest(),
            new_mask_sha256=hashlib.sha256(destination.read_bytes()).hexdigest(),
            rgb_sha256=hashlib.sha256(Path(r['rgb']).read_bytes()).hexdigest(),depth_sha256=hashlib.sha256(Path(r['depth_npy']).read_bytes()).hexdigest()))
        for column,(label,valid) in enumerate((('Raw RGB',None),('Original mask',old),('Measured-center mask',mask))):
            pixels=rgb.copy()
            if valid is not None:pixels[~valid]=255
            sheet.paste(Image.fromarray(pixels).resize((256,256)),(column*256,i*280+24))
            draw.text((column*256+4,i*280+4),f'View {i}: {label}',fill='black')
    (out/'observations.jsonl').write_text(''.join(json.dumps(r)+'\n' for r in replayed))
    report=dict(source=str(source),API_calls=0,new_acquisition=False,GT_used_for_masking=False,
        source_observations_sha256=hashlib.sha256((source/'observations.jsonl').read_bytes()).hexdigest(),
        repaired_observations_sha256=hashlib.sha256((out/'observations.jsonl').read_bytes()).hexdigest(),
        geometry_pose_unchanged=True,raw_RGB_depth_unchanged=True,views=rows,
        scope='Segmentation repair from already acquired single-camera depth. Larger mask is not an accuracy certificate; all methods need the same repaired package for a new comparison.')
    (out/'mask_repair.json').write_text(json.dumps(report,indent=2));sheet.save(out/'mask_review.jpg',quality=90)
    meta.update(mask_replay=True,source_capture=str(source),new_acquisition=False,raw_frames_reused=True,full_asset_accepted=False)
    (out/'metadata.json').write_text(json.dumps(meta,indent=2))
    (out/'evaluation').mkdir()
    for src,dst in ((source/'gt_mesh.ply',out/'gt_mesh.ply'),(source/'evaluation/reference_frame.json',out/'evaluation/reference_frame.json')):
        shutil.copy2(src,dst)
    print(json.dumps(dict(output=str(out),views=len(rows),restored_pixels=sum(r['restored_pixels'] for r in rows),API_calls=0)),flush=True)
    return report


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--source',type=Path,required=True);p.add_argument('--output',type=Path,required=True)
    args=p.parse_args();remask(args.source,args.output)
