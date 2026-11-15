"""Conservative storage and projection checks for an original-photo UV patch.

These checks use generated triangles and acquired depth, never target geometry.
They do not establish semantic correspondence or complete appearance quality.
"""
import numpy as np


def sampled_face_visibility(visibility, camera, triangles, barycentric):
    """First-hit tests with a bounded numerical retry for edge/vertex misses.

    Exact shared-edge rays may miss float32 triangles. Retry ONLY missing hits
    at a point at most 1 micrometre toward the same face's centroid. An actual
    foreground hit remains an occlusion; missing both tests remains unknown.
    Full original-face depth/mask support must be checked separately.
    """
    triangles=np.asarray(triangles,float);bary=np.asarray(barycentric,float)
    camera=np.asarray(camera,float)
    if (triangles.ndim!=3 or triangles.shape[1:]!=(3,3) or bary.ndim!=2 or bary.shape[1]!=3
            or (bary<0).any() or not np.allclose(bary.sum(1),1,atol=1e-12)
            or camera.shape!=(3,) or not all(np.isfinite(x).all() for x in (triangles,bary,camera))):
        raise ValueError('Invalid face visibility stencil')
    points=np.einsum('ki,fij->fkj',bary,triangles)
    flat=points.reshape(-1,3)
    hit=visibility.first_hit_distance(camera,flat,extra_distance_m=.00005)
    distance=np.linalg.norm(flat-camera,axis=1)
    visible=np.isfinite(hit)&(np.abs(hit-distance)<=.0001)
    missing=np.flatnonzero(~np.isfinite(hit))
    rescued=0;maximum_shift=0.
    if len(missing):
        toward=triangles.mean(1)[:,None,:]-points
        shift=toward*np.minimum(.001,1e-6/np.maximum(np.linalg.norm(toward,axis=2),1e-30))[:,:,None]
        candidate=(points+shift).reshape(-1,3)[missing]
        retry=visibility.visible(camera,candidate,tolerance_m=.0001)
        visible[missing]=retry
        rescued=int(retry.sum())
        maximum_shift=float(np.linalg.norm(shift.reshape(-1,3)[missing],axis=1).max(initial=0))
    return visible.reshape(points.shape[:2]).all(1),dict(
        exact_missing_hit_samples=len(missing),numerical_retry_visible_samples=rescued,
        maximum_retry_displacement_m=maximum_shift,foreground_hits_overridden=0,
        scope='Missing first hits only, same-face interior retry <=1 micrometre; ordinary 0.1 mm first-hit tolerance and full original depth support retained.')


def triangle_filter_pixels(triangle_uv, warp_margin_px=.15):
    """All source pixels used by bilinear cells intersecting a photo triangle.

    A separating-axis test excludes exterior bounding-box cells. Expand cells
    by the allowed affine projection error, then include all four filter
    corners. This retains conservative edge support without testing unrelated
    pixels in the far corner of the triangle's bounding rectangle.
    """
    uv=np.asarray(triangle_uv,float)
    low=np.floor(uv.min(0)-warp_margin_px).astype(int)
    high=np.floor(uv.max(0)+warp_margin_px).astype(int)
    if np.prod(high-low+1)>4096:
        return None
    yy,xx=np.mgrid[low[1]:high[1]+1,low[0]:high[0]+1]
    centers=np.c_[xx.ravel()+.5,yy.ravel()+.5]
    edges=np.roll(uv,-1,axis=0)-uv
    axes=np.r_[np.eye(2),np.c_[-edges[:,1],edges[:,0]]]
    projection=uv@axes.T
    projected_centers=centers@axes.T
    radii=(.5+warp_margin_px)*abs(axes).sum(1)
    overlap=((projected_centers+radii>=projection.min(0)-1e-9)
        &(projected_centers-radii<=projection.max(0)+1e-9)).all(1)
    cells=np.c_[xx.ravel(),yy.ravel()][overlap]
    return np.unique(np.concatenate([cells+[dx,dy] for dx,dy in ((0,0),(1,0),(0,1),(1,1))]),axis=0)


def vacant_atlas_rectangle(triangle_uvs, size, patch_wh, margin=8, block=8):
    """Find unused atlas storage, including filter margins of existing faces.

    Occupy bounding rectangles, not only triangle interiors: this protects old
    triangle gutters and is deliberately conservative for irregular charts.
    """
    uv=np.asarray(triangle_uvs,float)
    wh=np.asarray(patch_wh,int)
    if (uv.ndim!=3 or uv.shape[1:]!=(3,2) or not np.isfinite(uv).all()
            or (uv<0).any() or (uv>1).any() or size%block or margin<2
            or wh.shape!=(2,) or (wh<=0).any()):
        raise ValueError('Need finite in-range UVs and a bounded atlas patch')
    occupied=np.zeros((size//block,size//block),bool)
    lower=np.floor((uv.min(1)*size-margin)/block).astype(int).clip(0,len(occupied))
    upper=np.ceil((uv.max(1)*size+margin)/block).astype(int).clip(0,len(occupied))
    for (x0,y0),(x1,y1) in zip(lower,upper):occupied[y0:y1,x0:x1]=True
    cols,rows=np.ceil((wh+2*margin)/block).astype(int)
    if max(cols,rows)>len(occupied):raise ValueError('Native photo does not fit the existing atlas')
    prefix=np.pad(occupied.astype(np.int32),((1,0),(1,0))).cumsum(0).cumsum(1)
    counts=prefix[rows:,cols:]-prefix[:-rows,cols:]-prefix[rows:,:-cols]+prefix[:-rows,:-cols]
    available=np.argwhere(counts==0)
    if not len(available):raise ValueError('No unused atlas rectangle; retain the asset or use the ordinary rebaker')
    y,x=available[0]*block
    return int(x+margin),int(y+margin)


def supported_photo_faces(triangles_camera, intrinsics, depth, mask, box_xyxy,
                          *, tolerance_m=.002, minimum_facing=.6, maximum_warp_px=.15,
                          return_diagnostics=False):
    """Verify every bilinear source pixel touched by the projected triangle.

    This includes filtering and allowed affine-warp margins. Existing
    self/robot visibility checks must additionally run before adoption.
    """
    triangles=np.asarray(triangles_camera,float);k=np.asarray(intrinsics,float)
    depth=np.asarray(depth,float);mask=np.asarray(mask,bool);box=np.asarray(box_xyxy,float)
    if (triangles.ndim!=3 or triangles.shape[1:]!=(3,3) or not np.isfinite(triangles).all()
            or depth.shape!=mask.shape or depth.ndim!=2 or k.shape!=(4,) or (k[:2]<=0).any()
            or box.shape!=(4,) or not np.isfinite(box).all() or (box[2:]<=box[:2]).any()):
        raise ValueError('Invalid measured photo projection')
    uv=triangles[:,:,:2]/np.maximum(triangles[:,:,2,None],1e-12)*k[:2]+k[2:]
    normal=np.cross(triangles[:,1]-triangles[:,0],triangles[:,2]-triangles[:,0])
    normal/=np.maximum(np.linalg.norm(normal,axis=1,keepdims=True),1e-12)
    toward=-triangles.mean(1);toward/=np.maximum(np.linalg.norm(toward,axis=1,keepdims=True),1e-12)
    in_box=((uv>=box[:2])&(uv<=box[2:])).all(axis=(1,2))
    eligible=in_box.copy()
    counts=dict(total_faces=len(triangles),outside_selected_rectangle=int((~in_box).sum()))
    def require(name,condition):
        counts[name]=int((eligible&~condition).sum())
        eligible[:]&=condition
    require('behind_camera',(triangles[:,:,2]>.01).all(1))
    require('insufficient_facing',(normal*toward).sum(1)>=minimum_facing)
    bary=np.array([[.5,.5,0],[.5,0,.5],[0,.5,.5],[1/3,1/3,1/3]])
    mid=np.einsum('ki,fij->fkj',bary,triangles)
    projected=mid[:,:,:2]/np.maximum(mid[:,:,2,None],1e-12)*k[:2]+k[2:]
    affine=np.einsum('ki,fij->fkj',bary,uv)
    require('perspective_warp',np.linalg.norm(projected-affine,axis=2).max(1)<=maximum_warp_px)
    counts.update(outside_image_or_oversized=0,filter_outside_selected_crop=0,depth_or_mask_support=0)
    h,w=depth.shape
    for fid in np.flatnonzero(eligible):
        # Bound work; larger/steep triangles can use the existing per-texel
        # projective baker instead of accepting an imprecise affine UV map.
        pixels=triangle_filter_pixels(uv[fid],maximum_warp_px)
        if (pixels is None or not len(pixels) or (pixels<0).any()
                or (pixels[:,0]>=w).any() or (pixels[:,1]>=h).any()):
            counts['outside_image_or_oversized']+=1;eligible[fid]=False;continue
        if ((pixels<np.floor(box[:2])).any() or (pixels>=np.ceil(box[2:])).any()):
            counts['filter_outside_selected_crop']+=1;eligible[fid]=False;continue
        directions=np.c_[(pixels-k[2:])/k[:2],np.ones(len(pixels))]
        denominator=directions@normal[fid]
        z=(normal[fid]@triangles[fid,0])/np.where(abs(denominator)>1e-9,denominator,np.nan)
        x,y=pixels.T
        if not (mask[y,x]&np.isfinite(depth[y,x])&np.isfinite(z)&(z>.01)
                &(abs(depth[y,x]-z)<tolerance_m)).all():
            counts['depth_or_mask_support']+=1;eligible[fid]=False
    counts['supported_before_ray_visibility']=int(eligible.sum())
    if return_diagnostics:
        return eligible,uv,dict(disjoint_face_counts=counts,tolerance_m=tolerance_m,
            minimum_facing=minimum_facing,maximum_warp_px=maximum_warp_px,
            support_footprint='Bilinear cells intersecting the triangle, including the allowed affine-warp margin; plane depth evaluated at each filter pixel.',
            scope='Sequential rejection counts, not area fractions or independent quality. Depth/facing/warp thresholds unchanged.')
    return eligible,uv
def restore_local_measured_mask(mask,depth,box,intrinsics,object_from_camera,first_hit,unoccluded=None):
    """Recover a local color-mask omission against existing measured geometry.

    Only pixels inside the Agent's patch, agreeing with the generated mesh's
    first ray hit within 1 mm and connected to existing foreground, are added.
    This is conditional texture support, never an independent pose certificate.
    """
    import numpy as np
    mask=np.asarray(mask,bool);depth=np.asarray(depth);out=mask.copy()
    if mask.shape!=depth.shape:raise ValueError('Mask/depth grids differ')
    x0,y0,x1,y1=map(int,box);h,w=mask.shape
    if not 0<=x0<x1<=w or not 0<=y0<y1<=h:raise ValueError('Patch outside source image')
    local=mask[y0:y1,x0:x1];z=depth[y0:y1,x0:x1]
    valid=np.isfinite(z)&(z>.03)&(z<4)
    yy,xx=np.where(valid);camera=np.c_[xx+x0,yy+y0,np.ones(len(xx))].astype(float)
    fx,fy,cx,cy=intrinsics;camera[:,:2]=(camera[:,:2]-[cx,cy])/[fx,fy];camera*=z[yy,xx,None]
    transform=np.asarray(object_from_camera,float);points=camera@transform[:3,:3].T+transform[:3,3]
    eye=transform[:3,3];distance=np.linalg.norm(points-eye,axis=1)
    supported=np.abs(first_hit(eye,points)-distance)<=.001
    if unoccluded is not None:supported &= unoccluded(points)
    permitted=np.zeros(local.shape,bool);permitted[yy,xx]=supported
    selected=local&permitted
    while True:
        expanded=selected.copy()
        expanded[1:] |= selected[:-1];expanded[:-1] |= selected[1:]
        expanded[:,1:] |= selected[:,:-1];expanded[:,:-1] |= selected[:,1:]
        expanded &= permitted
        if np.array_equal(expanded,selected):break
        selected=expanded
    out[y0:y1,x0:x1] |= selected
    return out,{'added_pixels':int((out&~mask).sum()),'patch_pixels':int(local.size),
        'initial_foreground_pixels':int(local.sum()),'measured_mesh_agreement_pixels':int(permitted.sum()),
        'maximum_first_hit_error_m':.001,'GT_used':False,'depth_invented':False,
        'scope':'Local texture-mask support conditional on generated measured mesh; requires current sensor depth and optional robot veto. Not geometry completion or independent registration.'}

