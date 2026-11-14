"""Subpixel camera-Z sampling within measured, depth-continuous pixel cells."""
import numpy as np


def sample_inverse_depth(depth, mask, uv, max_jump_m):
    """Interpolate inverse Z, which is affine on a perspective image of a plane.

    All four sensor pixels must be valid and depth-continuous. Do not interpolate
    across foreground masks, unknown rays, depth discontinuities or image edges.
    """
    depth=np.asarray(depth);mask=np.asarray(mask,bool);uv=np.asarray(uv,float)
    if depth.ndim!=2 or mask.shape!=depth.shape or uv.ndim!=2 or uv.shape[1]!=2:
        raise ValueError('Expected matching depth/mask and N x 2 image coordinates')
    if not np.isfinite(max_jump_m) or max_jump_m<=0:raise ValueError('Positive depth continuity bound required')
    values=np.full(len(uv),np.nan);accepted=np.zeros(len(uv),bool)
    finite=np.isfinite(uv).all(axis=1);ids=np.flatnonzero(finite)
    xy=np.floor(uv[ids]).astype(np.int64);h,w=depth.shape
    inside=(xy[:,0]>=0)&(xy[:,1]>=0)&(xy[:,0]<w-1)&(xy[:,1]<h-1)
    ids=ids[inside];xy=xy[inside]
    if not len(ids):return values,accepted
    x,y=xy.T
    z=np.column_stack([depth[y,x],depth[y,x+1],depth[y+1,x],depth[y+1,x+1]])
    known=np.column_stack([mask[y,x],mask[y,x+1],mask[y+1,x],mask[y+1,x+1]])
    good=known.all(axis=1)&np.isfinite(z).all(axis=1)&(z>.03).all(axis=1)&(z<4.).all(axis=1)
    good&=(z.max(axis=1)-z.min(axis=1))<=max_jump_m
    ids=ids[good];xy=xy[good];z=z[good]
    a,b=(uv[ids]-xy).T
    weights=np.column_stack([(1-a)*(1-b),a*(1-b),(1-a)*b,a*b])
    values[ids]=1./np.sum(weights/z,axis=1);accepted[ids]=True
    return values,accepted
