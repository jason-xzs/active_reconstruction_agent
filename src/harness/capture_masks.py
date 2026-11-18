"""Inspect and subtract model-selected image regions without segmentation guesses."""
import hashlib
from pathlib import Path
import numpy as np
from PIL import Image, ImageDraw


def capture_framing(mask):
    """Describe measured image boundaries, without guessing hidden object extent."""
    mask=np.asarray(mask,dtype=bool)
    if mask.ndim!=2:raise ValueError('Capture mask must be two-dimensional')
    y,x=np.where(mask);h,w=mask.shape
    if not len(x):return dict(target_pixels=0,target_box_pixels=[0,0],image_boundary_contacts=[],detail_resolution='no retained target pixels')
    margins=dict(left=int(x.min()),top=int(y.min()),right=int(w-1-x.max()),bottom=int(h-1-y.max()))
    contacts=[side for side,gap in margins.items() if gap<=1]
    bounds=[int(np.ptp(x))+1,int(np.ptp(y))+1]
    return dict(target_pixels=len(x),target_box_pixels=bounds,margin_pixels=margins,image_boundary_contacts=contacts,
        detail_resolution=('partial target at image boundary; reframe and check shared visible surfaces' if contacts else
            'coarse overview; seek wrist closeup' if min(bounds)<80 else 'sufficient pixel dimensions; inspect sharpness and occlusion'),
        framing_scope='Boundary contact indicates possible truncation, not proof of bad segmentation. A large visible fragment does not establish a complete object or enough overlap for registration. Keep useful partial measurements; inspect raw photos before the next capture.')


def exclude_polygon(mask, polygon):
    points = np.asarray(polygon, dtype=float)
    if points.ndim != 2 or points.shape[1] != 2 or not 3 <= len(points) <= 20:
        raise ValueError('Use 3..20 full-image polygon vertices')
    if not np.isfinite(points).all() or (points < 0).any() or (points > 1000).any():
        raise ValueError('Polygon coordinates must be finite and within 0..1000')
    h, w = mask.shape
    selection = Image.new('1', (w, h))
    ImageDraw.Draw(selection).polygon([tuple(p) for p in points / 1000 * [w, h]], fill=1)
    result = mask.astype(bool) & ~np.asarray(selection, dtype=bool)
    removed = int(mask.astype(bool).sum() - result.sum())
    if removed == 0:
        raise ValueError('Polygon removed no current mask pixels; inspect the mask coordinates')
    if result.sum() < 100:
        raise ValueError('Polygon leaves insufficient observed object pixels')
    return result, removed


def mask_review(record, output):
    """One full-image context plus identical raw/masked enlarged crops."""
    rgb = Image.open(record['rgb']).convert('RGB')
    mask = np.load(record['mask_npy']).astype(bool)
    if mask.shape != (rgb.height, rgb.width):
        raise ValueError('Mask and photograph shapes differ')
    ys, xs = np.where(mask)
    if not len(xs):
        raise ValueError('Empty source mask')
    pad = max(10, int(max(np.ptp(xs), np.ptp(ys)) * .2))
    box = (max(0, int(xs.min()) - pad), max(0, int(ys.min()) - pad),
           min(rgb.width, int(xs.max()) + pad + 1), min(rgb.height, int(ys.max()) + pad + 1))
    masked = Image.fromarray(np.where(mask[..., None], np.asarray(rgb), 255).astype('uint8'))
    sheet = Image.new('RGB', (1200, 470), 'white')
    labels = ['Full source image', 'Raw crop', 'Current retained pixels']
    panels = [rgb.copy(), rgb.crop(box), masked.crop(box)]
    draw = ImageDraw.Draw(sheet)
    for i, (label, panel) in enumerate(zip(labels, panels)):
        if i == 0:
            panel.thumbnail((390, 390))
        else:
            scale = min(390 / panel.width, 390 / panel.height)
            panel = panel.resize((round(panel.width * scale), round(panel.height * scale)), Image.Resampling.NEAREST)
        sheet.paste(panel, (400 * i, 45))
        draw.text((400 * i + 5, 8), label, fill='black')
    normalized = [box[0] / rgb.width * 1000, box[1] / rgb.height * 1000,
                  box[2] / rgb.width * 1000, box[3] / rgb.height * 1000]
    camera=record.get('source_camera','unspecified')
    draw.text((5, 442), f'View {record["id"]} ({camera}); crop in FULL-image 0..1000 coordinates: '+str([round(v, 2) for v in normalized]), fill='black')
    sheet.save(output)
    return dict(view_id=record['id'],source_camera=camera,full_image_size=[rgb.width, rgb.height],
                framing=capture_framing(mask),
                crop_xyxy_1000=normalized,mask_pixels=int(mask.sum()),
                mask_sha256=hashlib.sha256(Path(record['mask_npy']).read_bytes()).hexdigest(),
                coordinates='All edit coordinates refer to the FULL original image, not either crop',
                note='Enlargement adds no new detail. Only exclude visibly identified non-object pixels.')
