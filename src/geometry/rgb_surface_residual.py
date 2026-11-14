"""Generated first-surface residuals against acquired RGB stereo only."""
import hashlib,json
from pathlib import Path
import cv2
import numpy as np
from scipy.spatial import cKDTree
import trimesh
from geometry.model_ray_visibility import ModelRayVisibility
from geometry.rgb_mvs_constraints import read_colmap_map


def inspect_surface(mesh_path,mvs,planes=None,max_samples_per_view=500,views=None):
    mesh_path=Path(mesh_path);mvs=Path(mvs)
    protocol=json.loads((mvs/'protocol.json').read_text())
    if protocol.get('sensor_depth_used') is not False or protocol.get('GT_used_for_generation') is not False:
        raise ValueError('Expected audited RGB-only stereo evidence')
    if protocol.get('learned_depth_used'):raise ValueError('This check requires stereo correspondences')
    point_path=mvs/'target_points.npz';points=np.load(point_path)['xyz']
    if not len(points):raise ValueError('No fused RGB correspondences')
    tree=cKDTree(points);mesh=trimesh.load(mesh_path,force='mesh',process=False)
    rays=ModelRayVisibility(mesh.vertices,mesh.faces)
    rng=np.random.default_rng(31);rows=[]
    def summary(residual):
        good=np.isfinite(residual);values=residual[good]
        return {'samples':len(residual),'generated_surface_hit_fraction':float(good.mean()),
            'median_signed_ray_error_mm':float(np.median(values)*1000) if len(values) else None,
            'median_absolute_ray_error_mm':float(np.median(np.abs(values))*1000) if len(values) else None,
            'p95_absolute_ray_error_mm':float(np.quantile(np.abs(values),.95)*1000) if len(values) else None,
            'within_2mm_fraction_including_misses':float((good&(np.abs(residual)<=.002)).mean())}
    allowed={(v['source_camera'],v['capture_index']) for v in views if v.get('phase')=='pregrasp'} if views is not None else None
    for record in protocol['records']:
        # Held registration and finger occlusion need separate uncertainty
        # handling. Start with the same clean identity anchors as the IoU guard.
        if record.get('phase')!='pregrasp':continue
        if allowed is not None and (record['camera'],record['step']) not in allowed:continue
        depth=read_colmap_map(mvs/'workspace/stereo/depth_maps'/(record['name']+'.geometric.bin'))
        mask=cv2.erode(np.load(record['mask_path']).astype(np.uint8),np.ones((3,3),np.uint8))>0
        lo,hi=record['depth_range'];y,x=np.where(mask&np.isfinite(depth)&(depth>=lo)&(depth<=hi))
        if len(y)<100:continue
        if len(y)>max_samples_per_view:
            chosen=rng.choice(len(y),max_samples_per_view,replace=False);y=y[chosen];x=x[chosen]
        z=depth[y,x];fx,fy,cx,cy=record['intrinsics']
        offset=0 if protocol.get('pixel_convention')=='opencv_to_colmap_plus_half' else -.5
        pc=np.c_[(x-cx-offset)*z/fx,(y-cy-offset)*z/fy,z]
        pose=np.asarray(record['T_object_camera']);eye=pose[:3,3]
        xyz=pc@pose[:3,:3].T+eye
        xyz=xyz[tree.query(xyz)[0]<=.0015]
        if len(xyz)<30:continue
        residual=rays.first_hit_distance(eye,xyz)-np.linalg.norm(xyz-eye,axis=1)
        row={'camera':record['camera'],'capture_index':record['step'],**summary(residual),'planes':[]}
        for plane in (planes or {}).get('planes',[]):
            equation=np.array(plane['plane_equation_n_dot_x_plus_d_equals_zero'])
            belongs=np.abs(xyz@equation[:3]+equation[3])<=.0007
            if belongs.sum()>=20:
                row['planes'].append({'plane_id':plane['plane_id'],**summary(residual[belongs])})
        rows.append(row)
    return {'method':'First generated-mesh ray intersection versus geometrically consistent calibrated RGB stereo',
        'GT_read':False,'sensor_depth_used':False,'ray_engine':rays.engine,'views':rows,
        'mesh_sha256':hashlib.sha256(mesh_path.read_bytes()).hexdigest(),
        'target_points_sha256':hashlib.sha256(point_path.read_bytes()).hexdigest(),
        'interpretation':'Signed error = generated ray length minus RGB stereo ray length. Negative means the generated surface lies in front of measured RGB evidence; positive means behind. These are uncertain RGB consistency residuals, not GT accuracy. Unknown/unsupported pixels are excluded. Refit metric surfaces without inventing holes or hidden thickness.'}
