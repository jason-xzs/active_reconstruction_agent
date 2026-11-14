"""Deterministic plane hypotheses from calibrated RGB correspondence points.

These constrain an agent's metric edit coordinates. A RANSAC patch is not proof
of a manufactured plane; RGB semantics and current renders must still agree.
"""
import hashlib,json
from pathlib import Path
import numpy as np


def fit_planes(points,threshold=.0007,max_planes=5,min_fraction=.10,minimum_inplane_span_m=.008):
    if (not 0 < threshold <= .01 or not 1 <= max_planes <= 32 or not .01 <= min_fraction <= .5
            or not np.isfinite(minimum_inplane_span_m) or not 0 < minimum_inplane_span_m <= .1):
        raise ValueError('Invalid bounded plane fit')
    points=np.asarray(points,float)
    points=points[np.isfinite(points).all(axis=1)]
    rng=np.random.default_rng(29)
    if len(points)>12000:points=points[rng.choice(len(points),12000,replace=False)]
    total=len(points);remaining=points.copy();planes=[]
    minimum=max(100,int(total*min_fraction))
    for _ in range(max_planes):
        if len(remaining)<minimum:break
        best=np.zeros(len(remaining),bool)
        for trial in range(300):
            tri=remaining[rng.choice(len(remaining),3,replace=False)]
            normal=np.cross(tri[1]-tri[0],tri[2]-tri[0]);length=np.linalg.norm(normal)
            if length<1e-8:continue
            normal/=length
            support=np.abs((remaining-tri[0])@normal)<=threshold
            if support.sum()>best.sum():best=support
        if best.sum()<minimum:break
        for _ in range(3):
            xyz=remaining[best];center=xyz.mean(axis=0)
            _,_,basis=np.linalg.svd(xyz-center,full_matrices=False);normal=basis[-1]
            best=np.abs((remaining-center)@normal)<=threshold
        xyz=remaining[best];center=xyz.mean(axis=0)
        _,_,basis=np.linalg.svd(xyz-center,full_matrices=False);normal=basis[-1]
        if normal[np.argmax(np.abs(normal))]<0:normal=-normal
        uv=(xyz-center)@basis[:2].T;lo,hi=np.quantile(uv,[.01,.99],axis=0)
        if min(hi-lo)<minimum_inplane_span_m:remaining=remaining[~best];continue
        rectangle=np.array([[lo[0],lo[1]],[hi[0],lo[1]],[hi[0],hi[1]],[lo[0],hi[1]]])@basis[:2]+center
        error=np.abs((xyz-center)@normal)
        planes.append({'plane_id':len(planes),'point_object_m':center.tolist(),'unoriented_unit_normal':normal.tolist(),
            'plane_equation_n_dot_x_plus_d_equals_zero':[float(x) for x in normal]+[-float(normal@center)],
            'sample_support_points':len(xyz),'fraction_of_all_sampled_points':len(xyz)/total,
            'rms_residual_mm':float(np.sqrt(np.mean(error**2))*1000),'p95_residual_mm':float(np.quantile(error,.95)*1000),
            'inplane_98pct_span_mm':((hi-lo)*1000).tolist(),
            'support_rectangle_object_m':rectangle.tolist(),
            'rectangle_warning':'Statistical extent of supported points, NOT a target boundary, plate size or permission to invent geometry.'})
        remaining=remaining[~best]
    return {'input_finite_points':total,'distance_threshold_mm':threshold*1000,
        'minimum_inplane_span_mm':minimum_inplane_span_m*1000,'planes':planes}


def inspect_planes(mvs,views):
    mvs=Path(mvs);protocol=json.loads((mvs/'protocol.json').read_text())
    if protocol.get('GT_used_for_generation') is not False or protocol.get('sensor_depth_used') is not False:
        raise ValueError('Plane hypotheses require audited RGB-only correspondences')
    path=mvs/'target_points.npz';report=fit_planes(np.load(path)['xyz'])
    for plane in report['planes']:
        points=np.array([plane['point_object_m'],*plane['support_rectangle_object_m']]);projected=[]
        for view in views:
            rotation=np.array(view['camera_rotation_ros_to_object']);eye=np.array(view['camera_position_object']);k=np.array(view['intrinsics'])
            pc=(points-eye)@rotation
            if np.any(pc[:,2]<=.005):continue
            uv=pc[:,:2]/pc[:,2,None]*k[:2]+k[2:]
            projected.append({'view_id':view['id'],'center_xy_pixels':uv[0].tolist(),'support_rectangle_xy_pixels':uv[1:].tolist()})
        plane['calibrated_projections']=projected
    report.update(method='Fixed-seed RANSAC and SVD on acquired RGB correspondence points',
        GT_read=False,sensor_depth_used=False,target_points_sha256=hashlib.sha256(path.read_bytes()).hexdigest(),
        scope='Statistical local plane hypotheses, not source-asset geometry or plane identities. Use only for surfaces that RGB independently shows to be planar. Dimensions, holes and hidden thickness remain unresolved. No mesh edit performed.')
    return report
