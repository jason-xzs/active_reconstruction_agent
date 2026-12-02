"""Validate one full-image SAM object prompt before invoking a model."""
import numpy as np


def validate_capture_prompt(prompt,width,height):
    box=np.asarray(prompt['box_xyxy_1000'],dtype=float)
    positive=np.asarray(prompt['positive_points_1000'],dtype=float).reshape(-1,2)
    negative=np.asarray(prompt.get('negative_points_1000',[]),dtype=float).reshape(-1,2)
    if box.shape!=(4,) or not np.isfinite(box).all() or (box<0).any() or (box>1000).any() or (box[2:]<=box[:2]).any():
        raise ValueError('Use an increasing full-image object box in 0..1000 coordinates')
    points=np.concatenate([positive,negative])
    if not len(positive) or not np.isfinite(points).all() or (points<0).any() or (points>1000).any():
        raise ValueError('Object points must use full-image 0..1000 coordinates')
    extent=(box[2:]-box[:2])*np.asarray([width,height])/1000
    if (extent<1).any():
        raise ValueError('Object box spans less than one image pixel. Box AND points must use 0..1000 units, not 0..1; for example [0.2,0.2,0.8,0.8] is [200,200,800,800] when those fractions describe the intended box. Inspect the source and correct the request; no automatic rescaling was applied.')
    if ((positive<box[:2]-1e-6)|(positive>box[2:]+1e-6)).any():
        raise ValueError('Positive object points lie outside the supplied object box. Check the same full-image 0..1000 units and make the box contain the intended positive points. Negative points may remain outside.')
    return box,positive,negative
