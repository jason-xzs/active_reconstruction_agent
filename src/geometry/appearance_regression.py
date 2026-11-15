"""Conservative rollback for widespread observed-RGB deterioration.

Uses the same calibrated pixels on unchanged geometry. This is not an albedo
metric, a perceptual quality certificate, or independent benchmark evaluation.
"""
from pathlib import Path
import hashlib
import json
import shutil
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
    edit=np.abs(after-before).mean(2)
    blocks=[];h,w=support.shape
    for row in range(grid):
        for col in range(grid):
            y0,y1=row*h//grid,(row+1)*h//grid;x0,x1=col*w//grid,(col+1)*w//grid
            mask=support[y0:y1,x0:x1]
            if mask.sum()<64:continue
            b=float(eb[y0:y1,x0:x1][mask].mean());a=float(ea[y0:y1,x0:x1][mask].mean())
            blocks.append(dict(xyxy=[x0,y0,x1,y1],pixels=int(mask.sum()),before_MAE=b,after_MAE=a,delta=a-b,
                edit_MAE=float(edit[y0:y1,x0:x1][mask].mean())))
    enough=len(blocks)>=4
    changes=np.array([b['delta'] for b in blocks])
    mean_before=float(eb[support].mean()) if support.any() else None
    mean_after=float(ea[support].mean()) if support.any() else None
    fraction=float(np.mean(changes>2/255)) if len(changes) else None
    widespread=bool(enough and mean_after-mean_before>2/255 and fraction>=.75)
    # Unchanged torso/background must not outvote a harmful edit confined to a
    # muzzle or pad. Select affected blocks using BEFORE/AFTER only, independent
    # of the photograph's error. Reuse the original noise, support and majority
    # thresholds, and still require corroboration in two acquired views.
    changed=[b for b in blocks if b['edit_MAE']>2/255]
    changed_pixels=sum(b['pixels'] for b in changed)
    changed_delta=(sum(b['pixels']*b['delta'] for b in changed)/changed_pixels) if changed else None
    changed_fraction=float(np.mean([b['delta']>2/255 for b in changed])) if changed else None
    local=bool(len(changed)>=4 and changed_delta>2/255 and changed_fraction>=.75)
    return dict(common_pixels=int(support.sum()),before_MAE=mean_before,after_MAE=mean_after,
        evaluated_blocks=len(blocks),worsened_block_fraction=fraction,
        widespread_deterioration=widespread,materially_changed_blocks=len(changed),
        changed_block_mean_delta=changed_delta,changed_block_worsened_fraction=changed_fraction,
        localized_deterioration=local,blocks=blocks)


def appearance_edit_guard(inputs,views,before_images,after_images,*,anchor_images=None):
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
    failures=[r['view_id'] for r in rows if r['widespread_deterioration'] or r['localized_deterioration']]
    report=dict(accepted=len(failures)<2,checked=bool(rows),worsened_view_ids=failures,views=rows,
        criteria=dict(minimum_worsened_views=2,minimum_block_pixels=64,minimum_blocks_per_view=4,
            minimum_MAE_increase=2/255,minimum_worsened_block_fraction=.75,
            local_edit_support='At least four before/after-changed blocks; unchanged blocks cannot dilute their regression.'),
        GT_read=False,quality_accepted=False,
        scope='Veto widespread or materially changed-region RGB deterioration on unchanged geometry in at least two acquired views. '
              'No re-alignment or photometric correction. Includes lighting. '
              'Passing does not certify local markings, hidden appearance or full asset quality.')
    if anchor_images is not None:
        anchor=appearance_edit_guard(inputs,views,anchor_images,after_images)
        report.update(previous_checkpoint_accepted=report['accepted'],
            fixed_anchor_checked=anchor['checked'],fixed_anchor_accepted=anchor['accepted'],
            fixed_anchor_worsened_view_ids=anchor['worsened_view_ids'])
        report['accepted'] &= anchor['accepted']
        report['worsened_view_ids']=sorted(set(failures+anchor['worsened_view_ids']))
        for row,reference in zip(rows,anchor['views']):
            row.update(fixed_anchor_MAE=reference['before_MAE'],
                fixed_anchor_widespread_deterioration=reference['widespread_deterioration'],
                fixed_anchor_localized_deterioration=reference['localized_deterioration'])
        report['criteria']['fixed_anchor']='Same original accepted surface, acquired pixels, cameras and render lighting; the previous-checkpoint gate and the fixed-anchor gate must each pass independently.'
    return report


def ensure_appearance_anchor(directory,inputs,views,images,geometry_key,render_protocol,*,previous_anchor_root=None):
    """Keep the first accepted appearance for identical geometry and evidence.

    Images from an earlier cycle may be inherited only under the same content
    key. New geometry, calibration, photographs, masks or render lighting start
    a different anchor. This guards cumulative drift; it is not a best-of-run
    selection or a quality certificate. Corruption must not reset the anchor.
    """
    if len(views)!=len(images) or not views:raise ValueError('Incomplete appearance anchor')
    inputs=Path(inputs);directory=Path(directory)
    def digest(path):return hashlib.sha256(Path(path).read_bytes()).hexdigest()
    evidence=[dict(view=view,files={field:digest(inputs/view[field]) for field in ('image','mask') if view.get(field)}) for view in views]
    lighting={k:render_protocol.get(k) for k in ('audit_render_mode','lighting','lighting_frame','capture_lighting')}
    key=hashlib.sha256(json.dumps(dict(geometry=geometry_key,evidence=evidence,lighting=lighting),sort_keys=True).encode()).hexdigest()
    folder=directory/key
    if not folder.exists() and previous_anchor_root is not None:
        earlier=Path(previous_anchor_root)/key
        if earlier.is_dir():
            directory.mkdir(parents=True,exist_ok=True);shutil.copytree(earlier,folder)
    if not folder.exists():
        folder.mkdir(parents=True);files={};names=[]
        for i,path in enumerate(images):
            path=Path(path);alpha=path.with_name(path.stem.replace('view_','alpha_')+'.png')
            for src,name in ((path,f'view_{i}.png'),(alpha,f'alpha_{i}.png')):
                shutil.copy2(src,folder/name);files[name]=digest(folder/name)
            names.append(f'view_{i}.png')
        (folder/'manifest.json').write_text(json.dumps(dict(key=key,geometry_key=geometry_key,
            images=names,files_sha256=files,GT_read=False,quality_accepted=False,
            scope='First accepted checkpoint under identical geometry/evidence/lighting. Immutable cumulative-regression reference, not ground truth.'),indent=2))
    manifest=json.loads((folder/'manifest.json').read_text())
    if manifest.get('key')!=key or len(manifest.get('images',[]))!=len(views):raise ValueError('Appearance anchor identity changed')
    for name,expected in manifest['files_sha256'].items():
        if Path(name).name!=name or digest(folder/name)!=expected:raise ValueError('Appearance anchor content changed')
    return [str(folder/name) for name in manifest['images']]
