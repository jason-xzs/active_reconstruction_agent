"""Metric pose initialization from predicted object shape and sensor depth.

Camera distance is not object scale when predicted and sensor intrinsics differ.
Use within-surface distances for scale, then fit each measured camera cloud to
the corresponding predicted object points. No supplied extrinsics or CAD.
"""
import numpy as np


def fit_metric_poses(sensor_points,predicted_world_points):
    ratios=[]
    for source,target in zip(sensor_points,predicted_world_points):
        if min(len(source),len(target))<100:raise ValueError('Insufficient common measured/predicted surface')
        shift=max(1,len(source)//3)
        a=np.linalg.norm(source-np.roll(source,shift,axis=0),axis=1)
        b=np.linalg.norm(target-np.roll(target,shift,axis=0),axis=1)
        good=(a>np.quantile(a,.4))&(b>np.quantile(b,.4))&(b>1e-8)
        ratios.append(float(np.median(a[good]/b[good])))
    scale=float(np.median(ratios));poses=[];residuals=[]
    for source,target in zip(sensor_points,predicted_world_points):
        target=target*scale;sc=source.mean(0);tc=target.mean(0)
        u,_,vt=np.linalg.svd((source-sc).T@(target-tc))
        sign=np.eye(3);sign[-1,-1]=np.linalg.det(vt.T@u.T)
        rotation=vt.T@sign@u.T
        pose=np.eye(4);pose[:3,:3]=rotation;pose[:3,3]=tc-rotation@sc
        poses.append(pose)
        residuals.append(float(np.median(np.linalg.norm(source@rotation.T+pose[:3,3]-target,axis=1))))
    return poses,dict(metric_scale=scale,per_view_shape_scale_ratios=ratios,
        predicted_shape_fit_median_m=residuals,known_extrinsics_supplied=False,
        metric_scale_source='Within-view sensor/predicted surface distances; rigid per-view fit to scaled predicted object points, not camera-distance ratios')
