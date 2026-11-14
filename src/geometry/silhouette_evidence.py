"""Localized observation/model disagreement; RGB masks are evidence, not truth."""
import json
from pathlib import Path

import numpy as np
from PIL import Image
from scipy.ndimage import label


def compare_masks(observed, rendered):
    observed, rendered = np.asarray(observed, bool), np.asarray(rendered, bool)
    if observed.ndim != 2 or observed.shape != rendered.shape:
        raise ValueError('Silhouettes must share the calibrated image raster')
    union = observed | rendered
    if not observed.any():
        raise ValueError('Empty observation cannot constrain visible geometry')
    extra, missing = rendered & ~observed, observed & ~rendered
    regions = []
    for kind, mask in [('rendered_outside_observed', extra), ('observed_missing_from_render', missing)]:
        labels, count = label(mask)
        for index in range(1, count + 1):
            y, x = np.where(labels == index)
            # Suppress isolated raster noise in the region list only; IoU and
            # mismatch counts below include every pixel. This is no pass gate.
            if len(x) < 9:
                continue
            regions.append({'kind': kind, 'pixels': len(x),
                'bbox_xyxy_pixels': [int(x.min()), int(y.min()), int(x.max()), int(y.max())],
                'centroid_xy_pixels': [float(x.mean()), float(y.mean())]})
    return {'iou': float((observed & rendered).sum() / max(1, union.sum())),
        'observed_pixels': int(observed.sum()), 'rendered_pixels': int(rendered.sum()),
        'rendered_outside_observed_pixels': int(extra.sum()),
        'observed_missing_from_render_pixels': int(missing.sum()),
        'largest_regions': sorted(regions, key=lambda r: r['pixels'], reverse=True)[:8]}


def write_evidence(inputs, views, images):
    """Read the *retained* execution alpha, excluding robot-occluded masks."""
    inputs = Path(inputs)
    reports = []
    for view, image in zip(views, images):
        if view.get('phase') != 'pregrasp' or not view.get('mask'):
            continue
        image = Path(image)
        observed = np.asarray(Image.open(inputs / view['mask']).convert('L')) > 127
        rendered = np.asarray(Image.open(image.with_name(image.stem.replace('view_', 'alpha_') + '.png')).convert('L')) > 127
        report = compare_masks(observed, rendered)
        overlay = np.asarray(Image.open(inputs / view['image']).convert('RGB')).copy()
        overlay = (overlay.astype(float) * .35 + 255 * .65).astype(np.uint8)
        overlay[rendered & ~observed] = (235, 45, 45)
        overlay[observed & ~rendered] = (30, 100, 245)
        path = image.parent / f"silhouette_difference_{view['id']}.png"
        Image.fromarray(overlay).save(path)
        reports.append(dict(report, view_id=view['id'], image=str(path)))
    result = {'views': reports,
        'legend': 'Red: generated silhouette outside observed mask; blue: observed target missing from generated silhouette. Coordinates use the calibrated cropped image raster.',
        'scope': 'Clean RGB-mask agreement only, no GT. Inspect original RGB and independent clean views before treating a mask discrepancy as actual geometry. Robot-occluded views are excluded; do not erase genuine clean-view cutouts based on an occlusion in another view.'}
    if images:
        (Path(images[0]).parent / 'silhouette_evidence.json').write_text(json.dumps(result, indent=2))
    return result
