"""Render saved assets at saved input cameras; create text-free research panels.

The manifest declares current versus historical calibrated conditions. No
reference mesh, appearance transfer, inpainting or geometry repair is used.
"""
from _bootstrap import ROOT
from project_paths import WORKSPACE
import argparse
import hashlib
import json
import math
import os
import shutil
import subprocess
from pathlib import Path
import numpy as np
from PIL import Image


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def gallery(pairs, path, size=640, columns=2):
    # Each column is a source/reconstruction pair, with source ABOVE output.
    gutter=32; margin=32; gap=12
    width=columns*size+(columns-1)*gutter+2*margin
    height=math.ceil(len(pairs)/columns)*(2*size+gap+gutter)-gutter+2*margin
    sheet=Image.new('RGB',(width,height),'white')
    for i,pair in enumerate(pairs):
        x=margin+(i%columns)*(size+gutter); y=margin+(i//columns)*(2*size+gap+gutter)
        for j,im in enumerate(pair):
            scale=min(size/im.width,size/im.height)
            im=im.resize((round(im.width*scale),round(im.height*scale)),Image.Resampling.LANCZOS)
            sheet.paste(im,(x+(size-im.width)//2,y+j*(size+gap)+(size-im.height)//2))
    sheet.save(path)


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--manifest',type=Path,required=True)
    p.add_argument('--output',type=Path,required=True)
    a=p.parse_args()
    manifest=json.loads(a.manifest.read_text());rows=manifest['assets'];pairs=[]
    a.output.mkdir(parents=True,exist_ok=False)
    blender=WORKSPACE/'omnisugar/software/blender-4.5.3-linux-x64/blender'
    for row in rows:
        out=a.output/row['id'];out.mkdir()
        scene=Path(row['scene']);source=Path(row['source_image'])
        camera=out/'camera.json';camera.write_text(json.dumps(row['camera'],indent=2))
        before=sha(scene)
        command=[str(blender),'-b','-t','4','--python-exit-code','3','--python',
            str(ROOT/'scripts/blender_render_acquired_view.py'),'--','--scene',str(scene),
            '--camera',str(camera),'--output',str(out/'render_native.png')]
        with (out/'render.log').open('w') as log:
            env=dict(os.environ,LD_LIBRARY_PATH=str(WORKSPACE/'omnisugar/envs/isaac/lib')+os.pathsep+os.getenv('LD_LIBRARY_PATH',''))
            subprocess.run(command,stdout=log,stderr=subprocess.STDOUT,check=True,env=env)
        if sha(scene)!=before:raise ValueError('Read-only rendering mutated the input scene')
        raw=Image.open(source).convert('RGB');render=Image.open(out/'render_native.png').convert('RGBA')
        if raw.size!=render.size:raise ValueError('Source and render sizes differ')
        if row.get('source_mask'):
            mask_path=Path(row['source_mask'])
            mask=np.load(mask_path)>0 if mask_path.suffix=='.npy' else np.array(Image.open(mask_path))>0
            if mask.ndim==3:mask=mask.any(-1)
        else:
            pixels=np.array(raw).astype(float)
            border=np.concatenate([pixels[0],pixels[-1],pixels[:,0],pixels[:,-1]])
            background=np.median(border,axis=0)
            mask=np.max(np.abs(pixels-background),axis=-1)>18
        # One identical crop for the pair. Include ALL rendered foreground,
        # including wrong or stray geometry, rather than cosmetically hiding it.
        mask=np.logical_or(mask,np.array(render)[...,3]>0)
        yy,xx=np.where(mask)
        if not len(xx):raise ValueError('No foreground')
        pad=max(12,round(max(np.ptp(xx),np.ptp(yy))*.08))
        box=(max(0,int(xx.min())-pad),max(0,int(yy.min())-pad),
             min(raw.width,int(xx.max())+pad+1),min(raw.height,int(yy.max())+pad+1))
        white=Image.new('RGBA',render.size,'white');white.alpha_composite(render)
        original=raw.crop(box);prediction=white.convert('RGB').crop(box)
        original.save(out/'original.png');prediction.save(out/'reconstruction.png')
        pair=(original,prediction);pairs.append(pair)
        gallery([pair],out/'pair.png',columns=1)
        row.update(scene_sha256=before,source_image_sha256=sha(source),crop_xyxy=list(box),
                   render_sha256=sha(out/'render_native.png'),geometry_or_material_edited=False,
                   source_mask_sha256=sha(row['source_mask']) if row.get('source_mask') else None)
        print(row['id'],flush=True)
    gallery(pairs,a.output/'all_assets.png',columns=len(pairs))
    for scope in ('current_unknown_extrinsics','historical_calibrated'):
        chosen=[pair for pair,row in zip(pairs,rows) if row['protocol_group']==scope]
        if chosen:gallery(chosen,a.output/(scope+'.png'),columns=len(chosen))
    manifest.update(layout='Two rows: all originals on top, corresponding reconstructions below. No text on images.',
        reference_mesh_used=False,generated_pixels=False,
        scope='Retained exported assets, not a claim that every asset passed independent full-quality acceptance.')
    (a.output/'manifest.json').write_text(json.dumps(manifest,ensure_ascii=False,indent=2))


if __name__=='__main__':main()
