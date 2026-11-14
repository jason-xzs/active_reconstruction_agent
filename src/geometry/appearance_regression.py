"""Conservative rollback for widespread observed-RGB deterioration.

Uses the same calibrated pixels on unchanged geometry. This is not an albedo
metric, a perceptual quality certificate, or independent benchmark evaluation.
"""
from pathlib import Path
import numpy as np
from PIL import Image
from scipy.ndimage import binary_erosion


def compare_appearance(observed, before, after, support, *, grid=8):
    observed,before,after=[np.asarray(x,float)/255 for x in (observed,before,after)]
    support=np.asarray(support,bool)
    if (observed.ndim!=3 or observed.shape[-1]!=3 or observed.shape!=before.shape
            or observed.shape!=after.shape or support.shape!=observed.shape[:2]
            or not all(np.isfinite(x).all() for x in (observed,before,after))):
        raise ValueError('Appearance regression requires finite aligned RGB rasters and support')
    # Keep foreground pixels fixed for both candidates; excluded background
    # cannot hide a regression. Erosion suppresses calibrated-mask boundaries.
    support=binary_erosion(support,iterations=2)
    eb=np.abs(before-observed).mean(2);ea=np.abs(after-observed).mean(2)
    blocks=[];h,w=support.shape
    for row in range(grid):
        for col in range(grid):
            y0,y1=row*h//grid,(row+1)*h//grid;x0,x1=col*w//grid,(col+1)*w//grid
            mask=support[y0:y1,x0:x1]
            if mask.sum()<64:continue
            b=float(eb[y0:y1,x0:x1][mask].mean());a=float(ea[y0:y1,x0:x1][mask].mean())
            blocks.append(dict(xyxy=[x0,y0,x1,y1],pixels=int(mask.sum()),before_MAE=b,after_MAE=a,delta=a-b))
    enough=len(blocks)>=4
    changes=np.array([b['delta'] for b in blocks])
    mean_before=float(eb[support].mean()) if support.any() else None
    mean_after=float(ea[support].mean()) if support.any() else None
    fraction=float(np.mean(changes>2/255)) if len(changes) else None
    widespread=bool(enough and mean_after-mean_before>2/255 and fraction>=.75)
    return dict(common_pixels=int(support.sum()),before_MAE=mean_before,after_MAE=mean_after,
        evaluated_blocks=len(blocks),worsened_block_fraction=fraction,
        widespread_deterioration=widespread,blocks=blocks)


def appearance_edit_guard(inputs,views,before_images,after_images):
    if len(views)!=len(before_images) or len(views)!=len(after_images):
        raise ValueError('Missing calibrated appearance view')
    inputs=Path(inputs);rows=[]
    for view,before,after in zip(views,before_images,after_images):
        if not view.get('mask') or view.get('registration_valid') is False:continue
        before,after=Path(before),Path(after)
        def alpha(path):
            name=path.stem.replace('view_','alpha_')+'.png'
            return np.asarray(Image.open(path.with_name(name)).convert('L'))>127
        support=np.asarray(Image.open(inputs/view['mask']).convert('L'))>127
        support &= alpha(before)&alpha(after)
        images=[np.asarray(Image.open(path).convert('RGB')) for path in
            (inputs/view['image'],before,after)]
        rows.append(dict(view_id=view['id'],**compare_appearance(*images,support)))
    failures=[r['view_id'] for r in rows if r['widespread_deterioration']]
    return dict(accepted=len(failures)<2,checked=bool(rows),worsened_view_ids=failures,views=rows,
        criteria=dict(minimum_worsened_views=2,minimum_block_pixels=64,minimum_blocks_per_view=4,
            minimum_MAE_increase=2/255,minimum_worsened_block_fraction=.75),
        GT_read=False,quality_accepted=False,
        scope='Veto only widespread RGB deterioration on unchanged geometry in at least two acquired views. '
              'No re-alignment or photometric correction. Includes lighting. '
              'Passing does not certify local markings, hidden appearance or full asset quality.')
