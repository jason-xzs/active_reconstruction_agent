"""Restore enclosed mask omissions only where measured depth supports a surface.

No depth is invented. Open contours, invalid depth and background through-holes
remain excluded. Robot/table exclusion is still applied by downstream fusion.
"""
import numpy as np
from scipy import ndimage


def restore_supported_holes(mask,depth):
    mask=np.asarray(mask,dtype=bool);depth=np.asarray(depth)
    if mask.shape!=depth.shape:raise ValueError('Mask/depth shape mismatch')
    valid=np.isfinite(depth)&(depth>.03)&(depth<4)
    holes=ndimage.binary_fill_holes(mask)&~mask
    labels,count=ndimage.label(holes);result=mask.copy();audit=[]
    for label in range(1,count+1):
        hole=labels==label;area=int(hole.sum())
        rim=ndimage.binary_dilation(hole,iterations=2)&mask
        row={'pixels':area,'accepted':False}
        if area>max(16,int(mask.sum()*.15)):
            row['reason']='large_ambiguous_hole'
        elif valid[hole].mean()<.99 or not rim.any() or valid[rim].mean()<.99:
            row['reason']='missing_measured_depth'
        else:
            # Nearest rim depth follows the local slant more closely than a
            # global median. A foreground raised patch may be closer; a gap
            # revealing a deeper background is not a missing target surface.
            _,nearest=ndimage.distance_transform_edt(~(rim&valid),return_indices=True)
            delta=depth[hole]-depth[tuple(nearest[:,hole])]
            low,high=np.quantile(delta,[.01,.99])
            row.update(depth_offset_p01_m=float(low),depth_offset_p99_m=float(high))
            if low>=-.020 and high<=.004:
                result[hole&valid]=True;row.update(accepted=True,reason='continuous_measured_foreground')
            else:row['reason']='depth_discontinuity_or_background'
        audit.append(row)
    return result,{'added_pixels':int((result&~mask).sum()),'holes':audit,
                   'depth_invented':False,'scope':'Conservative RGB-D mask cleanup, not semantic part completion.'}
