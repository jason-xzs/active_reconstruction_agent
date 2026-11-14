"""Measured RGB-D feature registration when surface normals lose pose rank.

Descriptors identify fixed material points; depth supplies both endpoint XYZs.
A held-out correspondence subset and dense surface gate reject unsupported poses.
"""
import numpy as np
from scipy.spatial import cKDTree
from scipy.spatial.transform import Rotation
from sensing.vision_geometry import transform


def rigid_fit(source, target):
    center_a=source.mean(0);center_b=target.mean(0)
    u,_,vt=np.linalg.svd((source-center_a).T@(target-center_b))
    correction=np.eye(3);correction[2,2]=np.linalg.det(vt.T@u.T)
    rotation=vt.T@correction@u.T
    pose=np.eye(4);pose[:3,:3]=rotation;pose[:3,3]=center_b-rotation@center_a
    return pose


def register_rgbd_pairs(reference, observed, prior, *, dense_reference, dense_observed):
    report=dict(accepted=False,method='RGBD_material_correspondence_registration',sensor_depth_used=True,GT_used=False,
                tentative_correspondences=len(reference),reason='too_few_RGBD_correspondences')
    if len(reference)<20:return None,report
    train=np.arange(len(reference))%4!=0;held=~train
    rng=np.random.default_rng(31);best=np.zeros(train.sum(),bool)
    a,b=reference[train],observed[train]
    for _ in range(240):
        ids=rng.choice(len(a),3,replace=False)
        singular=np.linalg.svd(a[ids]-a[ids].mean(0),compute_uv=False)
        if singular[1]<.002:continue
        pose=rigid_fit(a[ids],b[ids])
        good=np.linalg.norm(a@pose[:3,:3].T+pose[:3,3]-b,axis=1)<.003
        if good.sum()>best.sum():best=good
    if best.sum()<12:return None,dict(report,reason='insufficient_RGBD_inliers')
    pose=rigid_fit(a[best],b[best])
    spectrum=np.linalg.svd(a[best]-a[best].mean(0),compute_uv=False)
    error=np.linalg.norm(reference@pose[:3,:3].T+pose[:3,3]-observed,axis=1)
    hold=held&(error<.003)
    shift=float(np.linalg.norm(pose[:3,3]-prior[:3,3]))
    angle=float(Rotation.from_matrix(pose[:3,:3]@prior[:3,:3].T).magnitude())
    local=(dense_observed-pose[:3,3])@pose[:3,:3]
    distance=cKDTree(dense_reference).query(local)[0]
    close=distance<.008
    report.update(train_inliers=int(best.sum()),holdout_points=int(hold.sum()),
        heldout_inlier_fraction=float(hold.sum()/held.sum()),
        holdout_rmse_m=float(np.sqrt(np.mean(error[hold]**2))) if hold.any() else None,
        feature_span_singular_m=spectrum.tolist(),translation_update_m=shift,rotation_update_deg=float(np.degrees(angle)),
        dense_overlap=float(close.mean()),dense_distance_p90_m=float(np.quantile(distance[close],.9)) if close.any() else None)
    accepted=(spectrum[1]>.005 and spectrum[1]/spectrum[0]>.12 and hold.sum()>=4
        and report['heldout_inlier_fraction']>=.65 and report['holdout_rmse_m']<.0018
        and close.mean()>.35 and report['dense_distance_p90_m']<.004 and shift<.025 and angle<.3)
    report.update(accepted=bool(accepted),reason='registered_RGBD_features' if accepted else 'RGBD_holdout_or_motion_gate_failed')
    return (pose if accepted else None),report


def feature_packet(record, rgb, depth, mask):
    import cv2
    from scipy.ndimage import binary_erosion
    safe=binary_erosion(mask,iterations=3)&np.isfinite(depth)&(depth>.1)
    keypoints,descriptors=cv2.SIFT_create(nfeatures=1500,contrastThreshold=.02).detectAndCompute(
        cv2.cvtColor(rgb,cv2.COLOR_RGB2GRAY),safe.astype('uint8')*255)
    if descriptors is None:return {'xyz':np.empty((0,3)),'descriptors':None}
    pixels=np.array([p.pt for p in keypoints]);xy=np.rint(pixels).astype(int)
    z=depth[xy[:,1],xy[:,0]]
    fx,fy,cx,cy=record['intrinsics']
    pc=np.c_[(pixels[:,0]-cx)*z/fx,(pixels[:,1]-cy)*z/fy,z]
    camera=transform(record['camera_pos_xyz'],record['camera_quat_wxyz'])
    world=pc@camera[:3,:3].T+camera[:3,3]
    return {'xyz':world,'descriptors':descriptors}


def match_packets(reference, observed):
    import cv2
    if reference['descriptors'] is None or observed['descriptors'] is None:return np.empty((0,3)),np.empty((0,3))
    matcher=cv2.BFMatcher(cv2.NORM_L2)
    def pairs(a,b):
        return {m.queryIdx:m.trainIdx for row in matcher.knnMatch(a,b,k=2) if len(row)==2
                for m,n in [row] if m.distance<.75*n.distance}
    forward=pairs(reference['descriptors'],observed['descriptors']);reverse=pairs(observed['descriptors'],reference['descriptors'])
    ids=[(i,j) for i,j in forward.items() if reverse.get(j)==i]
    if not ids:return np.empty((0,3)),np.empty((0,3))
    i,j=np.array(ids).T
    return reference['xyz'][i],observed['xyz'][j]
