"""Triangle UV tiles sized by generated metric edge length, without remeshing."""
import numpy as np


def triangle_tile_padding(tile):
    """Filtering guard proportional to tile size, at least two texels.

    A one-texel margin bleeds adjacent tiles under minification even when
    the level-zero atlas is fully dilated. This bounds, not eliminates,
    cross-tile filtering at arbitrarily distant/mipmapped views.
    """
    return max(2, int(tile)//16)


def metric_triangle_layout(triangles, texel_m, maximum_size=8192):
    triangles=np.asarray(triangles,float)
    if triangles.ndim!=3 or triangles.shape[1:]!=(3,3) or not len(triangles) or not np.isfinite(triangles).all():
        raise ValueError('Expected nonempty finite triangles')
    if not 1e-5<=texel_m<=.002:raise ValueError('Invalid metric texel spacing')
    edge=np.max([np.linalg.norm(triangles[:,i]-triangles[:,(i+1)%3],axis=1) for i in range(3)],axis=0)
    # Count usable sample intervals after BOTH filtering gutters. The former
    # +3 formula predated two-pixel gutters: an 8-pixel tile has only 3 usable
    # intervals, so many fine markings were sampled much coarser than requested.
    choices=np.array([8,16,32,64,128],np.int32)
    intervals=np.array([t-2*triangle_tile_padding(t)-1 for t in choices])
    needed=edge/texel_m
    index=np.searchsorted(intervals,needed,side='left').clip(0,len(choices)-1)
    tiles=choices[index]
    size=max(8,2**int(np.ceil(np.log2(np.sqrt(np.sum(tiles.astype(np.int64)**2))))))
    if size>maximum_size:raise ValueError('Metric atlas exceeds declared pixel budget')
    free={size:[(0,0)]};origins=np.empty((len(tiles),2),np.int32)
    # Descending power-of-two squares pack exactly into a quadtree. Disjoint
    # tiles own their gutters. Filtering beyond their margin can still bleed.
    for i in np.argsort(-tiles,kind='stable'):
        target=int(tiles[i]);available=target
        while available<=size and not free.get(available):available*=2
        if available>size:raise ValueError('Atlas packing overflow')
        x,y=free[available].pop()
        while available>target:
            available//=2
            free.setdefault(available,[]).extend([(x+available,y),(x,y+available),(x+available,y+available)])
        origins[i]=[x,y]
    padding=np.array([triangle_tile_padding(t) for t in tiles])
    step=edge/(tiles-2*padding-1)
    report=dict(parameterization='Generated metric edge-length triangle tiles',texel_spacing_m=float(texel_m),
        size=size,tile_counts={str(t):int((tiles==t).sum()) for t in np.unique(tiles)},
        padding_pixels_by_tile={str(t):triangle_tile_padding(t) for t in np.unique(tiles)},
        density_clamped_faces=int((step>texel_m).sum()),maximum_surface_step_m=float(step.max()),
        density_scope='Smallest tile meeting requested spacing after filtering margins; 128-pixel tile cap may limit very large faces. Atlas pixel budget still enforced; actual maximum step reported.',
        geometry_modified=False,GT_read=False)
    return origins,tiles,size,report


def triangle_tile_samples(tile):
    padding=triangle_tile_padding(tile)
    yy,xx=np.mgrid[padding:tile-padding,padding:tile-padding];inside=xx+yy<=tile-1
    xy=np.c_[xx[inside],yy[inside]].astype(np.int32)
    uv=(xy-padding)/(tile-2*padding-1)
    return xy,np.c_[1-uv.sum(axis=1),uv].astype(np.float32)


def metric_triangle_samples(triangles,origins,tiles):
    triangles=np.asarray(triangles,float);normals=np.cross(triangles[:,1]-triangles[:,0],triangles[:,2]-triangles[:,0])
    normals/=np.maximum(np.linalg.norm(normals,axis=1,keepdims=True),1e-20)
    points=[];ns=[];pixels=[];owners=[];weights=[]
    for tile in np.unique(tiles):
        ids=np.flatnonzero(tiles==tile);xy,bary=triangle_tile_samples(int(tile));n=len(xy)
        points.append(np.einsum('ab,nbc->nac',bary,triangles[ids]).reshape(-1,3))
        ns.append(np.repeat(normals[ids],n,axis=0));pixels.append((origins[ids,None,:]+xy[None,:,:]).reshape(-1,2))
        owners.append(np.repeat(ids,n).astype(np.int32));weights.append(np.tile(bary,(len(ids),1)))
    return tuple(np.concatenate(x) for x in (points,ns,pixels,owners,weights))


def fill_metric_gutters(atlas,origins,tiles):
    for tile in np.unique(tiles):
        tile=int(tile);padding=triangle_tile_padding(tile)
        yy,xx=np.indices((tile,tile));sy=yy.clip(padding,tile-padding-1);sx=xx.clip(padding,tile-padding-1)
        outside=sx+sy>tile-1
        sx[outside]=np.ceil((xx[outside]-yy[outside]+tile-1)/2).astype(int).clip(padding,tile-padding-1)
        sy[outside]=tile-1-sx[outside]
        ids=np.flatnonzero(tiles==tile)
        for start in range(0,len(ids),1024):
            xy=origins[ids[start:start+1024]];x=xy[:,0,None,None];y=xy[:,1,None,None]
            atlas[y+yy,x+xx]=atlas[y+sy,x+sx]
