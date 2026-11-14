"""Compose offline Blender reference/prediction renders without recolouring."""
from _bootstrap import ROOT
import argparse
import json
from pathlib import Path
import imageio.v2 as imageio
import numpy as np
from PIL import Image,ImageDraw,ImageFont
import matplotlib


def sheet(folder,tag,prediction_label='VIGA reconstruction',geometry=False,appearance_note=None):
    canvas=Image.new('RGB',(1024,560),'white');draw=ImageDraw.Draw(canvas)
    draw.font=ImageFont.truetype(str(Path(matplotlib.get_data_path())/'fonts/ttf/DejaVuSans.ttf'),14)
    for index,label in enumerate(('original','reconstructed')):
        im=Image.open(folder/f'{label}_{tag}.png').convert('RGBA')
        if tag=='top':im=im.transpose(Image.Transpose.ROTATE_180)
        canvas.paste(im,(512*index,30),im)
        draw.text((512*index+15,8),'Original asset' if index==0 else prediction_label,fill='black')
    draw.text((15,545),'Same camera/scale; uniform material, studio lighting. Geometry inspection only.' if geometry else (appearance_note or 'Same camera/scale; unlit appearance. Unseen surfaces are generated estimates.'),fill='black')
    return canvas


def main():
    parser=argparse.ArgumentParser();parser.add_argument('--run',type=Path,required=True);run=parser.parse_args().run
    folder=run/'comparison_frames'
    meta=json.loads((run/'metadata.json').read_text())
    backend=meta.get('reconstruction_backend',meta.get('framework','Reconstruction'))
    label='VIGA' if backend.startswith('VIGA') else backend
    manifest=run/'source_manifest.json'
    selected=json.loads(manifest.read_text()).get('model') if manifest.exists() else None
    model=meta.get('model') or selected
    if model:label=model+' + '+label
    label=meta.get('comparison_label') or label
    note='Partial RGB-D mesh: reverse views may see the inner front shell. RGB includes lighting.' if meta.get('method')=='measured_RGBD_surface_with_observed_RGB' else None
    top=sheet(folder,'top',label,appearance_note=note);oblique=sheet(folder,'003',label,appearance_note=note);back=sheet(folder,'underside',label,appearance_note=note)
    image=Image.new('RGB',(1024,1680),'white')
    for i,part in enumerate((top,oblique,back)):image.paste(part,(0,i*560))
    image.save(run/'asset_comparison.png')
    if (run/'geometry_frames/reconstructed_underside.png').exists():
        geometry=Image.new('RGB',(1024,1680),'white')
        for i,tag in enumerate(('top','003','underside')):geometry.paste(sheet(run/'geometry_frames',tag,'Reconstructed geometry',geometry=True),(0,i*560))
        geometry.save(run/'geometry_comparison.png')
    with imageio.get_writer(run/'asset_comparison.mp4',fps=12,codec='libx264') as writer:
        for tag in ['top']*18+[f'{i:03d}' for i in range(36)]+['underside']*18:
            writer.append_data(np.asarray(sheet(folder,tag,label,appearance_note=note)))
    print(run/'asset_comparison.png')


if __name__=='__main__':main()
