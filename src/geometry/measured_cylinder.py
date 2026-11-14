"""Robust cylindrical-surface hypothesis from registered sensor points.

This estimates the exposed lateral surface, not hidden endpoints, construction
membership or a complete solid. Caller must independently establish that a
cylinder is an appropriate operation from photographs.
"""
import numpy as np
from scipy.optimize import least_squares


def fit_measured_cylinder(points, tolerance_m=.0003):
    xyz=np.asarray(points,float)
    if (xyz.ndim!=2 or xyz.shape[1]!=3 or len(xyz)<100 or not np.isfinite(xyz).all()
            or not 0<tolerance_m<=.001):raise ValueError('Need finite measured cylinder support')
    center=np.median(xyz,axis=0);x=xyz-center
    scale=float(np.linalg.norm(np.ptp(xyz,axis=0)))
    if scale<.003:raise ValueError('Measured region too small for cylinder fitting')
    _,basis=np.linalg.eigh(x.T@x/len(x));candidates=[]
    for k in range(3):
        a0=basis[:,k];u=basis[:,(k+1)%3];v=basis[:,(k+2)%3]
        def geometry(theta):
            axis=a0+theta[0]*u+theta[1]*v;axis/=np.linalg.norm(axis)
            point=center+theta[2]*u+theta[3]*v
            return axis,point,float(theta[4])
        def residual(theta):
            axis,point,radius=geometry(theta);d=xyz-point
            return np.linalg.norm(d-(d@axis)[:,None]*axis,axis=1)-radius
        r0=np.median(np.linalg.norm(x-(x@a0)[:,None]*a0,axis=1))
        guess=np.array([0,0,0,0,np.clip(r0,.0003,scale*.49)])
        fit=least_squares(residual,guess,bounds=([-1,-1,-scale,-scale,.0002],[1,1,scale,scale,scale*.5]),
            x_scale=[1,1,scale,scale,scale],loss='soft_l1',f_scale=tolerance_m*.5,max_nfev=120)
        distances=np.abs(residual(fit.x));inliers=distances<=tolerance_m
        if inliers.sum()<100:continue
        axis,point,radius=geometry(fit.x);d=xyz[inliers]-point;axial=d@axis
        radial=d-axial[:,None]*axis
        reference=np.eye(3)[np.argmin(np.abs(axis))];b1=np.cross(axis,reference);b1/=np.linalg.norm(b1);b2=np.cross(axis,b1)
        angles=np.sort(np.arctan2(radial@b2,radial@b1))
        coverage=float(2*np.pi-np.max(np.diff(np.r_[angles,angles[0]+2*np.pi])))
        span=float(np.ptp(axial));fraction=float(inliers.mean());rms=float(np.sqrt(np.mean(distances[inliers]**2)))
        valid=fraction>=.65 and coverage>=np.deg2rad(140) and span>=radius and rms<=tolerance_m*.65
        candidates.append(dict(axis_point_object_m=point.tolist(),axis_direction_object=axis.tolist(),radius_m=radius,
            measured_axial_range_m=np.quantile(axial,[.01,.99]).tolist(),inlier_fraction=fraction,
            inlier_count=int(inliers.sum()),angular_coverage_deg=float(np.degrees(coverage)),
            inlier_rms_m=rms,valid=bool(valid)))
    valid=[c for c in candidates if c['valid']]
    if not valid:raise ValueError('No sufficiently supported cylinder; inspect operation or acquire missing lateral evidence')
    best=min(valid,key=lambda c:(-c['inlier_fraction'],c['inlier_rms_m']))
    return dict(**best,input_points=len(xyz),tolerance_m=tolerance_m,
        scope='Conditional lateral-cylinder fit to acquired depth; measured axial range is observed support, not inferred end caps or a complete part. No scene changed; no CAD labels or geometry used.')
