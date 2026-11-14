"""Free-space constraints from calibrated RGB stereo, never sensor depth.

The signed field is positive behind an observed surface. Unknown pixels do not
carve anything. This cannot certify the shape of the unobserved back surface.
"""
import json
import hashlib
import warnings
from pathlib import Path
import cv2
import numpy as np


def read_colmap_map(path):
    """Read COLMAP's documented width&height&channels& float32 format."""
    with Path(path).open('rb') as stream:
        fields=[]
        for _ in range(3):
            value=bytearray()
            while True:
                c=stream.read(1)
                if not c:raise ValueError('Truncated COLMAP map header')
                if c==b'&':break
                value.extend(c)
                if len(value)>20:raise ValueError('Invalid COLMAP map header')
            fields.append(int(value))
        w,h,c=fields
        values=np.frombuffer(stream.read(),dtype='<f4')
    if min(w,h,c)<=0 or values.size!=w*h*c:raise ValueError('Invalid COLMAP map payload')
    return values.reshape((w,h,c),order='F').transpose(1,0,2).squeeze(axis=2) if c==1 else values.reshape((w,h,c),order='F').transpose(1,0,2)


def carve_rgb_mvs(points,field,directory,voxel,fusion_rule='auto',clean_records=None,require_fused_support=True):
    if fusion_rule not in ('auto','median_zero_surface'):raise ValueError('Unknown RGB fusion rule')
    directory=Path(directory);protocol=json.loads((directory/'protocol.json').read_text())
    if protocol.get('sensor_depth_used') is not False or protocol.get('GT_used_for_generation') is not False:
        raise ValueError('RGB MVS provenance must explicitly exclude sensor depth and GT')
    # Geometrically checked per-view maps can still disagree with the final
    # multi-view fusion. Repeated neighboring bad depths are correlated, so a
    # median alone must not allow them to erase a supported object part.
    fused_tree=None;support_report={'enabled':bool(require_fused_support)}
    if require_fused_support:
        from scipy.spatial import cKDTree
        path=directory/'target_points.npz'
        with np.load(path,allow_pickle=False) as data:fused=np.asarray(data['xyz'])
        if fused.ndim!=2 or fused.shape[1]!=3 or not len(fused) or not np.isfinite(fused).all():
            raise ValueError('Need finite fused RGB support before free-space carving')
        fused_tree=cKDTree(fused)
        support_report.update(points=len(fused),points_sha256=hashlib.sha256(path.read_bytes()).hexdigest(),
            distance_tolerance_m=max(.0015,2*voxel),
            scope='Consistency with acquired RGB fusion, not independent truth or proof of correct registration.')
    robust=fusion_rule=='median_zero_surface' or any(r.get('phase','pregrasp')!='pregrasp' for r in protocol['records'])
    evidence=[];constraints=[]
    clean_checks=[]
    if clean_records:
        from sensing.vision_geometry import transform
        for rec in clean_records:
            mask=np.load(rec['mask_npy']).astype(np.uint8)
            # Pixel uncertainty only; no GT-based distance/pose adjustment.
            allowed=cv2.dilate(mask,np.ones((5,5),np.uint8))
            pose=np.linalg.inv(transform(rec['object_pos_xyz'],rec['object_quat_wxyz']))@transform(rec['camera_pos_xyz'],rec['camera_quat_wxyz'])
            clean_checks.append((pose,np.asarray(rec['intrinsics']),allowed))
    for record in protocol['records']:
        mask=np.load(record['mask_path']).astype(np.uint8)
        mask=cv2.erode(mask,np.ones((3,3),np.uint8))>0
        depth=read_colmap_map(directory/'workspace/stereo/depth_maps'/(record['name']+'.geometric.bin'))
        if mask.shape!=depth.shape:raise ValueError('MVS crop calibration and depth dimensions differ')
        lo,hi=record['depth_range'];valid=mask&np.isfinite(depth)&(depth>=lo)&(depth<=hi)
        before_consistency=int(valid.sum())
        offset=0 if protocol.get('pixel_convention')=='opencv_to_colmap_plus_half' else -.5
        if fused_tree is not None and valid.any():
            y,x=np.where(valid);z=depth[y,x];fx,fy,cx,cy=record['intrinsics']
            camera_points=np.c_[(x-cx-offset)*z/fx,(y-cy-offset)*z/fy,z]
            pose=np.asarray(record['T_object_camera'])
            xyz=camera_points@pose[:3,:3].T+pose[:3,3]
            supported=fused_tree.query(xyz)[0]<=support_report['distance_tolerance_m']
            valid[y[~supported],x[~supported]]=False
        after_fused_support=int(valid.sum())
        if clean_checks and valid.any():
            y,x=np.where(valid);z=depth[y,x];fx,fy,cx,cy=record['intrinsics']
            camera_points=np.c_[(x-cx-offset)*z/fx,(y-cy-offset)*z/fy,z]
            pose=np.asarray(record['T_object_camera']);object_points=camera_points@pose[:3,:3].T+pose[:3,3]
            consistent=np.ones(len(z),bool)
            for camera_pose,intrinsics,allowed in clean_checks:
                pc=(object_points-camera_pose[:3,3])@camera_pose[:3,:3]
                uv=pc[:,:2]/np.maximum(pc[:,2,None],1e-6)*intrinsics[:2]+intrinsics[2:]
                xy=np.rint(uv).astype(int);h,w=allowed.shape
                inside=(pc[:,2]>.01)&(xy[:,0]>=0)&(xy[:,0]<w)&(xy[:,1]>=0)&(xy[:,1]<h)
                ids=np.flatnonzero(inside);inside[ids]&=allowed[xy[ids,1],xy[ids,0]]>0;consistent&=inside
            valid[y[~consistent],x[~consistent]]=False
        trusted=np.where(valid,depth,0).astype(np.float32)
        t=np.asarray(record['T_object_camera']);fx,fy,cx,cy=record['intrinsics']
        # COLMAP rays use centers at (0.5, 0.5); image-array remap uses (0, 0).
        # New exports add 0.5 to the OpenCV principal point, so native projection
        # is already the correct array coordinate. Legacy probes are disclosed.
        offset=0 if protocol.get('pixel_convention')=='opencv_to_colmap_plus_half' else -.5
        affected=0;constraint=np.full(len(points),np.nan,dtype=np.float32) if robust else None
        for start in range(0,len(points),20000):
            end=min(start+20000,len(points));pc=(points[start:end]-t[:3,3])@t[:3,:3]
            uv=pc[:,:2]/np.maximum(pc[:,2,None],1e-6)*[fx,fy]+[cx+offset,cy+offset]
            x,y=uv.astype(np.float32).T
            sampled=cv2.remap(trusted,x[:,None],y[:,None],cv2.INTER_NEAREST,borderMode=cv2.BORDER_CONSTANT,borderValue=0).ravel()
            active=(sampled>0)&(pc[:,2]>.01)
            # Two voxels plus one native pixel is a fixed discretization budget,
            # not fitted against the reference mesh or evaluation scores.
            margin=0 if fusion_rule=='median_zero_surface' else 2*voxel+sampled/min(fx,fy)
            signed=pc[:,2]-sampled+margin
            old=field[start:end];affected+=int(np.count_nonzero(active&(signed<old)))
            if robust:
                # Opposite surfaces must not vote as if they observe the same
                # voxel: only a narrow band behind each RGB-derived surface is
                # integrated. Median consensus suppresses one erroneous held
                # depth carving a tunnel through already observed front parts.
                band=4*voxel+sampled/min(fx,fy)
                constraint[start:end]=np.where(active&(signed<=band),signed,np.nan)
            else:field[start:end]=np.where(active,np.minimum(old,signed),old)
        evidence.append({'name':record['name'],'valid_target_pixels':int(valid.sum()),
            'pixels_before_fused_support_check':before_consistency,'pixels_after_fused_support_check':after_fused_support,
            'pixels_before_clean_silhouette_check':after_fused_support,'constrained_voxels':affected})
        if robust:constraints.append(constraint)
    if robust:
        stack=np.stack(constraints);count=np.isfinite(stack).sum(axis=0)
        with warnings.catch_warnings():
            warnings.simplefilter('ignore',RuntimeWarning)
            consensus=np.nanmedian(stack,axis=0)
        field[:]=np.where(count>=2,np.minimum(field,consensus),field)
    return {'method':'RGB_learned_depth_free_space_carving' if protocol.get('learned_depth_used') else 'RGB_stereo_observed_free_space_carving','directory':str(directory),'views':evidence,
        'learned_depth_used':bool(protocol.get('learned_depth_used',False)),
        'fused_surface_support_filter':support_report,
        'clean_silhouette_depth_check_views':len(clean_checks),'clean_silhouette_pixel_margin':2 if clean_checks else None,
        'fusion_rule':'median_zero_surface_min_two_observations' if fusion_rule=='median_zero_surface' else 'median_projective_band_min_two_observations' if robust else 'clean_pregrasp_free_space_intersection',
        'pixel_convention':protocol.get('pixel_convention','legacy_COLMAP_native_principal_point'),
        'sensor_depth_used':False,'source_GT_read':False,'surface_offset':'zero RGB stereo isosurface' if fusion_rule=='median_zero_surface' else 'two voxels plus one native image pixel',
        'unknown_surface_is_completed':False}
