"""Expose unassigned exported surface using existing photo poses, without labels."""
import hashlib
import numpy as np
from PIL import Image,ImageDraw


def unresolved_card(names,reviewed,views,inputs,output,render):
    unassigned=[name for name in names if name not in reviewed]
    if not unassigned:return None
    indices=[names.index(name) for name in unassigned];ranked=[]
    for identity,view in views.items():
        if view.get('pose_overlap_accepted') is False:continue
        labels,_=render(identity);count=int(np.isin(labels,indices).sum())
        if count:ranked.append((count,identity))
    selected=sorted(ranked,key=lambda r:(-r[0],r[1]))[:3]
    if not selected:return dict(name='UnresolvedSurface',diagnostic_only=True,source_group_names=unassigned,
        exported_geometry_present=True,evidence=[],review_image=None,detail_review_image=None,
        description='Unassigned geometry is not visible in accepted estimated photo views; do not silently merge it into a named part.')
    tile=384;sheet=Image.new('RGB',(tile*3,100+tile*len(selected)),'white');draw=ImageDraw.Draw(sheet)
    draw.text((12,8),'UNASSIGNED EXPORTED SURFACE - not background and not an extra semantic part',fill='black')
    draw.text((12,30),'Inspect source pixels before assigning ownership. Red uses estimated poses, not ground-truth labels.',fill='black')
    for col,title in enumerate(['Acquired photo','Unassigned surface projection','Actual export (unassigned red)']):
        draw.text((col*tile+12,72),title,fill='black')
    evidence=[]
    for row,(count,identity) in enumerate(selected):
        view=views[identity];path=inputs/view['image'];photo=np.array(Image.open(path).convert('RGB'))
        labels,shade=render(identity);mask=np.isin(labels,indices);visible=labels>=0
        overlay=photo.copy();overlay[mask]=(.45*overlay[mask]+.55*np.array([235,60,40])).astype(np.uint8)
        pixels=np.full(photo.shape,248,np.uint8);pixels[visible]=(180*shade[visible,None]).astype(np.uint8)
        pixels[mask]=(np.array([235,60,40])*shade[mask,None]).astype(np.uint8)
        for col,array in enumerate([photo,overlay,pixels]):
            sheet.paste(Image.fromarray(array).resize((tile,tile),Image.Resampling.LANCZOS),(col*tile,100+row*tile))
        draw.text((12,104+row*tile),f'view {identity}; unassigned projected pixels {count}',fill='black')
        evidence.append(dict(view_id=identity,unassigned_projected_pixels=count,
            photo_sha256=hashlib.sha256(path.read_bytes()).hexdigest()))
    path=output/'unassigned_surface.jpg';sheet.save(path,quality=94)
    return dict(name='UnresolvedSurface',diagnostic_only=True,source_group_names=unassigned,
        exported_geometry_present=True,evidence=evidence,review_image=path.name,detail_review_image=None,
        description='Existing exported surface without supported component ownership; inspect complementary photos and refine region assignments.',
        selection='Largest visible unassigned regions among all accepted acquired views; no evaluator inventory or GT.')
