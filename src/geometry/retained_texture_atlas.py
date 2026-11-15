"""Validate metric tiles and native photo charts before retaining an atlas.

Shader baking requires disjoint destination interiors. Native-chart overlaps
may be isolated into unused tiles; invalid layouts retain the ordinary baker.
"""
import numpy as np
from geometry.metric_texture_atlas import triangle_tile_padding


def _metric_tiles(triangle_uvs, size):
    uv=np.asarray(triangle_uvs,dtype=float)
    if (type(size) is not int or size<8 or size>8192 or size&(size-1)
            or uv.ndim!=3 or uv.shape[1:]!=(3,2) or not len(uv)
            or not np.isfinite(uv).all()):
        return None
    pixels=uv*size;tiles=np.zeros(len(uv),np.int32);origins=np.zeros((len(uv),2),np.int32)
    # Test all three corners, not just their bounding box. Preserve the exact
    # orientation used by metric_triangle_samples and fill_metric_gutters.
    for tile in (8,16,32,64,128):
        padding=triangle_tile_padding(tile);lo=padding+.5;hi=tile-padding-.5
        origin=np.rint(pixels[:,0]-lo).astype(np.int32)
        expected=origin[:,None]+np.array([[lo,lo],[hi,lo],[lo,hi]])
        match=np.max(np.abs(pixels-expected),axis=(1,2))<.002
        tiles[match]=tile;origins[match]=origin[match]
    return origins,tiles


def retained_metric_layout(triangle_uvs, size):
    layout=_metric_tiles(triangle_uvs,size)
    if layout is None:return None
    origins,tiles=layout
    if (np.any(tiles==0) or np.any(origins<0)
            or np.any(origins+tiles[:,None]>size)
            or np.any(origins%tiles[:,None])):return None
    # All tiles are aligned multiples of 8. A compact occupancy grid checks
    # gutter ownership too; shared UVs on distinct faces are not safe to bake.
    occupied=np.zeros((size//8,size//8),bool)
    for (x,y),tile in zip(origins//8,tiles//8):
        region=occupied[y:y+tile,x:x+tile]
        if region.any():return None
        region[:]=True
    return origins,tiles


def retained_mixed_layout(triangle_uvs, size, *, isolate_overlaps=False):
    """Validate metric tiles plus nonoverlapping native photo triangles.

    Photo patches are no longer right triangles in individual square tiles.
    Reject positive-area overlaps, out-of-range/degenerate UVs and proximity
    to a metric tile's gutter. Shared photo-chart edges are permitted. This is
    storage validation only: it does not certify photo correspondence.
    """
    layout=_metric_tiles(triangle_uvs,size)
    if layout is None:return None
    origins,tiles=layout;metric=tiles>0
    if not metric.any() or metric.all():return None
    retained=retained_metric_layout(np.asarray(triangle_uvs)[metric],size)
    if retained is None:return None
    origins,tiles=retained
    occupied=np.zeros((size//8,size//8),bool)
    for (x,y),tile in zip(origins//8,tiles//8):
        occupied[y:y+tile,x:x+tile]=True
    photos=np.asarray(triangle_uvs,dtype=float)[~metric]*size
    if (photos<2).any() or (photos>size-2).any():return None
    edges=np.roll(photos,-1,axis=1)-photos
    twice_area=edges[:,0,0]*(-edges[:,2,1])-edges[:,0,1]*(-edges[:,2,0])
    if (abs(twice_area)<1e-6).any():return None
    # Conservatively reserve all metric gutters and a two-pixel photo margin.
    lower=np.floor((photos.min(1)-2)/8).astype(int).clip(0,len(occupied))
    upper=np.ceil((photos.max(1)+2)/8).astype(int).clip(0,len(occupied))
    for (x0,y0),(x1,y1) in zip(lower,upper):
        if occupied[y0:y1,x0:x1].any():return None
    # Spatial bins bound candidate comparisons; SAT checks interiors, not just
    # bounding boxes, so neighboring triangles within one chart remain valid.
    low=photos.min(1);high=photos.max(1);bins={};epsilon=1e-7;conflicts=set()
    for i,triangle in enumerate(photos):
        lo=np.floor(low[i]/16).astype(int);hi=np.floor(high[i]/16).astype(int)
        if np.prod(hi-lo+1)>4096:return None
        keys=[(x,y) for x in range(lo[0],hi[0]+1) for y in range(lo[1],hi[1]+1)]
        ids=sorted({j for key in keys for j in bins.get(key,())})
        if ids:
            ids=np.asarray(ids,dtype=int)
            ids=ids[((high[ids]>low[i]+epsilon)&(high[i]>low[ids]+epsilon)).all(1)]
            if len(ids):
                other=photos[ids]
                all_edges=np.concatenate([np.broadcast_to(edges[i],(len(ids),3,2)),edges[ids]],axis=1)
                axes=np.stack([-all_edges[:,:,1],all_edges[:,:,0]],axis=-1)
                axes/=np.linalg.norm(axes,axis=2,keepdims=True)
                a=np.einsum('vi,nai->nva',triangle,axes)
                b=np.einsum('nvi,nai->nva',other,axes)
                overlap=((a.max(1)>b.min(1)+epsilon)&(b.max(1)>a.min(1)+epsilon)).all(1)
                if overlap.any():
                    if not isolate_overlaps:return None
                    conflicts.add(i);conflicts.update(int(j) for j in ids[overlap])
        for key in keys:bins.setdefault(key,[]).append(i)
    result=dict(origins=origins,tiles=tiles,metric_mask=metric,
                photo_triangles=int((~metric).sum()))
    if not conflicts:return result
    # Keep the source UV map for evaluating authored shaders. Only conflicting
    # faces get new disjoint destination tiles, at no lower UV-edge resolution
    # (within the existing per-face and whole-atlas budgets).
    destination=np.asarray(triangle_uvs,dtype=float).copy()
    photo_ids=np.flatnonzero(~metric)
    for (x0,y0),(x1,y1) in zip(np.floor((photos.min(1)-8)/8).astype(int).clip(0,len(occupied)),
                              np.ceil((photos.max(1)+8)/8).astype(int).clip(0,len(occupied))):
        occupied[y0:y1,x0:x1]=True
    for i in sorted(conflicts):
        edge=np.linalg.norm(edges[i],axis=1).max()
        choices=[t for t in (8,16,32,64,128) if t-2*triangle_tile_padding(t)-1>=edge]
        if not choices:return None
        tile=choices[0];blocks=tile//8;n=len(occupied)//blocks
        used=occupied.reshape(n,blocks,n,blocks).any(axis=(1,3))
        free=np.argwhere(~used)
        if not len(free):return None
        y,x=free[0]*blocks;occupied[y:y+blocks,x:x+blocks]=True
        origin=np.array([x,y])*8;pad=triangle_tile_padding(tile);lo=pad+.5;hi=tile-pad-.5
        destination[photo_ids[i]]=(origin+np.array([[lo,lo],[hi,lo],[lo,hi]]))/size
    # Full validation of the actual destination catches allocation mistakes.
    checked=retained_mixed_layout(destination,size)
    if checked is None:
        all_metric=retained_metric_layout(destination,size)
        if all_metric is not None:
            checked=dict(origins=all_metric[0],tiles=all_metric[1],
                         metric_mask=np.ones(len(destination),bool),photo_triangles=0)
    if checked is None:return None
    checked.update(destination_uvs=destination,isolated_overlap_faces=len(conflicts),
                   original_photo_triangles=len(photos))
    return checked
