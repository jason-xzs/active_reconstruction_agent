"""A diagnostic surface-slope image from measured depth, not object labels."""
import numpy as np


def depth_normal_image(depth, mask, intrinsics):
    depth=np.asarray(depth,dtype=float);mask=np.asarray(mask,dtype=bool)
    if depth.shape!=mask.shape or depth.ndim!=2:
        raise ValueError('Depth and foreground must be aligned 2D arrays')
    fx,fy,cx,cy=intrinsics
    if min(fx,fy)<=0:raise ValueError('Positive focal lengths required')
    y,x=np.mgrid[:depth.shape[0],:depth.shape[1]]
    good=mask & np.isfinite(depth) & (depth>.03) & (depth<4)
    d=np.where(good,depth,0.)
    points=np.stack([(x-cx)*d/fx,(y-cy)*d/fy,d],axis=-1)
    du=points[1:-1,2:]-points[1:-1,:-2]
    dv=points[2:,1:-1]-points[:-2,1:-1]
    n=np.cross(du,dv);length=np.linalg.norm(n,axis=-1)
    valid=good[1:-1,1:-1]&good[1:-1,2:]&good[1:-1,:-2]&good[2:,1:-1]&good[:-2,1:-1]&(length>1e-12)
    # Exclude derivatives that cross large depth discontinuities; thin
    # measured slopes remain visible but never imply separate parts.
    valid&=(np.abs(du[:,:,2])<.01)&(np.abs(dv[:,:,2])<.01)
    n/=np.maximum(length[:,:,None],1e-12)
    image=np.full((*depth.shape,3),255,dtype=np.uint8)
    image[1:-1,1:-1][valid]=np.clip((n[valid]+1)*127.5,0,255).astype(np.uint8)
    return image
