"""Static tabletop diagnostic segmentation in camera coordinates only.

This is not a grasp localizer or a held-object/robot-occlusion segmenter.
The support plane is estimated from this frame, never from a camera extrinsic.
"""
import numpy as np
from scipy.ndimage import label, binary_fill_holes


def tabletop_mask(depth, intrinsics, *, threshold_m=.003, seed=17):
    depth=np.asarray(depth,float);fx,fy,cx,cy=map(float,intrinsics)
    if depth.ndim!=2 or min(fx,fy)<=0:raise ValueError('Expected depth image and positive focal lengths')
    valid=np.isfinite(depth)&(depth>.05)&(depth<4)
    y,x=np.where(valid);z=depth[valid]
    points=np.c_[(x-cx)*z/fx,(y-cy)*z/fy,z]
    if len(points)<100:raise ValueError('Insufficient camera depth')
    rng=np.random.default_rng(seed);sample=points[rng.choice(len(points),min(2500,len(points)),replace=False)]
    triples=sample[rng.integers(0,len(sample),size=(256,3))]
    normals=np.cross(triples[:,1]-triples[:,0],triples[:,2]-triples[:,0]);norm=np.linalg.norm(normals,axis=1)
    keep=norm>1e-8;normals=normals[keep]/norm[keep,None]
    offsets=-np.einsum('ij,ij->i',normals,triples[keep,0])
    distance=np.abs(sample@normals.T+offsets)
    best=int(np.argmax((distance<threshold_m).sum(0)))
    inliers=sample[distance[:,best]<threshold_m]
    if len(inliers)<.25*len(sample):raise ValueError('No dominant measured support plane')
    centre=inliers.mean(0);_,_,vh=np.linalg.svd(inliers-centre,full_matrices=False)
    normal=vh[-1];offset=-float(normal@centre)
    if offset<0:normal=-normal;offset=-offset  # Camera is on the positive side.
    signed=points@normal+offset
    foreground=np.zeros(depth.shape,bool);foreground[y,x]=(signed>2*threshold_m)&(signed<.30)
    labels,count=label(foreground)
    if not count:raise ValueError('No foreground above observed plane')
    sizes=np.bincount(labels.ravel());sizes[0]=0
    candidates=np.flatnonzero(sizes>=100)
    if not len(candidates):raise ValueError('No substantial connected foreground')
    h,w=depth.shape
    # Only a declared isolated-tabletop diagnostic: choose a large central region.
    def score(index):
        yy,xx=np.where(labels==index)
        radius=((xx.mean()-w/2)/w)**2+((yy.mean()-h/2)/h)**2
        return sizes[index]/(1+8*radius)
    selected=int(max(candidates,key=score));mask=binary_fill_holes(labels==selected)&valid
    return mask,dict(mask_source='single_frame_camera_depth_plane',
        camera_extrinsics_used=False,GT_used=False,plane_camera=[*normal.tolist(),offset],
        ransac_seed=seed,plane_support_fraction=float(len(inliers)/len(sample)),
        foreground_pixels=int(mask.sum()),selection='largest centre-weighted connected region',
        limitations='Isolated static tabletop only; not validated for held objects, occluding robots, or multiple targets.')
