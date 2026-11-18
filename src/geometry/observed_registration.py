"""Rigid registration from native RGB-D material correspondences, no pose truth."""
import numpy as np
from scipy.spatial import cKDTree


def rigid_fit(a,b):
    ca,cb=a.mean(0),b.mean(0)
    u,_,vt=np.linalg.svd((a-ca).T@(b-cb));sign=np.eye(3);sign[2,2]=np.linalg.det(vt.T@u.T)
    r=vt.T@sign@u.T;t=np.eye(4);t[:3,:3]=r;t[:3,3]=cb-r@ca
    return t


def robust_correspondence_pose(a,b,seed=17,tolerance=.003):
    """RANSAC on train matches; never fit on the held-out matches used for gating."""
    a,b=np.asarray(a),np.asarray(b);n=len(a)
    report=dict(accepted=False,matches=n,reason='insufficient_correspondences')
    if n<12:return None,report
    ids=np.random.default_rng(seed).permutation(n);test=ids[::4];train=np.setdiff1d(ids,test)
    rng=np.random.default_rng(seed);best=np.zeros(len(train),bool)
    for _ in range(700):
        sample=rng.choice(train,3,replace=False)
        if min(np.linalg.svd(x[sample]-x[sample].mean(0),compute_uv=False)[1] for x in (a,b))<.001:continue
        t=rigid_fit(a[sample],b[sample])
        good=np.linalg.norm(a[train]@t[:3,:3].T+t[:3,3]-b[train],axis=1)<tolerance
        if good.sum()>best.sum():best=good
    if best.sum()<6:return None,dict(report,reason='insufficient_train_inliers')
    t=rigid_fit(a[train[best]],b[train[best]])
    err=np.linalg.norm(a[test]@t[:3,:3].T+t[:3,3]-b[test],axis=1);good=err<tolerance
    spectrum=np.linalg.svd(a[train[best]]-a[train[best]].mean(0),compute_uv=False)
    report.update(train_inliers=int(best.sum()),held_matches=len(test),held_inliers=int(good.sum()),
        held_fraction=float(good.mean()),held_rmse_m=float(np.sqrt(np.mean(err[good]**2))) if good.any() else None,
        span_singular_m=spectrum.tolist())
    accepted=good.sum()>=3 and good.mean()>=.5 and spectrum[1]>.004 and report['held_rmse_m']<.0025
    report.update(accepted=bool(accepted),reason='supported_material_points' if accepted else 'heldout_or_span_failed')
    return (t if accepted else None),report


def unproject(pixels,depth,intrinsics):
    xy=np.rint(pixels).astype(int);z=depth[xy[:,1],xy[:,0]];fx,fy,cx,cy=intrinsics
    return np.c_[(pixels[:,0]-cx)*z/fx,(pixels[:,1]-cy)*z/fy,z]


def sift_packet(rgb,depth,mask,k):
    import cv2
    safe=cv2.erode(mask.astype('uint8'),np.ones((3,3),np.uint8))>0
    safe &= np.isfinite(depth)&(depth>.03)&(depth<4)
    # Detect on raw RGB, excluding the artificial white mask edge.
    key,desc=cv2.SIFT_create(nfeatures=3000,contrastThreshold=.01,edgeThreshold=15).detectAndCompute(
        cv2.cvtColor(rgb,cv2.COLOR_RGB2GRAY),safe.astype('uint8')*255)
    pixels=np.array([p.pt for p in key]).reshape(-1,2)
    if not len(pixels):return dict(xyz=np.empty((0,3)),desc=None,rgb=np.empty((0,3)),pixels=pixels)
    xy=np.rint(pixels).astype(int)
    # Reject depth discontinuities: subpixel RGB on foreground with background Z is not a landmark.
    lo=cv2.erode(depth.astype('float32'),np.ones((3,3),np.uint8));hi=cv2.dilate(depth.astype('float32'),np.ones((3,3),np.uint8))
    good=safe[xy[:,1],xy[:,0]]&((hi-lo)[xy[:,1],xy[:,0]]<.006)
    pixels=pixels[good];xy=xy[good]
    return dict(xyz=unproject(pixels,depth,k),desc=desc[good],rgb=rgb[xy[:,1],xy[:,0]]/255.,pixels=pixels)


def match_packets(a,b):
    import cv2
    if a['desc'] is None or b['desc'] is None or min(len(a['desc']),len(b['desc']))<2:return np.empty((0,2),int)
    matcher=cv2.BFMatcher(cv2.NORM_L2)
    def pairs(x,y):return {m.queryIdx:m.trainIdx for row in matcher.knnMatch(x,y,k=2) if len(row)==2 for m,n in [row] if m.distance<.8*n.distance}
    forward=pairs(a['desc'],b['desc']);reverse=pairs(b['desc'],a['desc'])
    ids=np.array([(i,j) for i,j in forward.items() if reverse.get(j)==i],int).reshape(-1,2)
    if len(ids):
        # Raw observed RGB check admits illumination variation but rejects a different painted face.
        good=np.linalg.norm(a['rgb'][ids[:,0]]-b['rgb'][ids[:,1]],axis=1)<.28
        ids=ids[good]
    return ids


def dense_pair_check(a,b,ca,cb,t):
    moved=a@t[:3,:3].T+t[:3,3];dist,idx=cKDTree(b).query(moved)
    close=dist<.003
    reverse=cKDTree(moved).query(b)[0]<.003
    colors=np.linalg.norm(ca[close]-cb[idx[close]],axis=1)
    color_fraction=float((colors<.22).mean()) if len(colors) else 0.
    return dict(forward_support=float(close.mean()),reverse_support=float(reverse.mean()),
        color_support=color_fraction,median_color_l2=float(np.median(colors)) if len(colors) else None,
        accepted=bool(min(close.mean(),reverse.mean())>.12 and max(close.mean(),reverse.mean())>.3 and color_fraction>.75))
