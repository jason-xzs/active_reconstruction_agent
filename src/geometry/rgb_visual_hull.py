"""Calibrated RGB silhouette geometry, with no category template or GT reads.

This is an observation-derived initializer. Hidden concavities and unseen back
surfaces remain unresolved. Held, robot-occluded silhouettes are not hard carving
constraints in this first controlled implementation.
"""
from pathlib import Path
import hashlib,json
import cv2
import numpy as np
from scipy.ndimage import gaussian_filter,binary_fill_holes
from skimage.measure import marching_cubes
import trimesh
from sensing.vision_geometry import transform
from sensing.clean_reference_selection import silhouette_mask_rejection


def repair_tiny_mask_holes(mask,max_pixels=16):
    """Remove isolated raster-scale internal voids; preserve larger openings."""
    holes=binary_fill_holes(mask)&~mask
    count,labels,stats,_=cv2.connectedComponentsWithStats(holes.astype(np.uint8))
    repaired=mask.copy();filled=0
    for i in range(1,count):
        if stats[i,cv2.CC_STAT_AREA]<=max_pixels and max(stats[i,cv2.CC_STAT_WIDTH],stats[i,cv2.CC_STAT_HEIGHT])<=5:
            repaired[labels==i]=True;filled+=int(stats[i,cv2.CC_STAT_AREA])
    return repaired,filled


def reconstruct(source,voxel=.00065,constrain_height=True,mvs_directory=None,mask_hole_max_pixels=0,fusion_rule='auto',silhouette_consistent_depth=False,part_fits=None,reference_phases=('pregrasp',),require_fused_support=True):
    source=Path(source)
    geometry=json.loads((source/'vision/initial_geometry.json').read_text())
    bounds=np.asarray(geometry['bounds_world_m'],float);origin=bounds.mean(0)
    table=.75-origin[2]
    lower=bounds[0]-origin-[.012,.012,.006];lower[2]=table-.003
    upper=bounds[1]-origin+[.012,.012,.004 if constrain_height else .020]
    axes=[np.arange(a,b+voxel,voxel) for a,b in zip(lower,upper)]
    shape=tuple(map(len,axes))
    if np.prod(shape)>12000000:raise ValueError('Visual hull grid exceeds fixed memory budget')
    points=np.stack(np.meshgrid(*axes,indexing='ij'),axis=-1).reshape(-1,3).astype(np.float32)
    field=(points[:,2]-table).astype(np.float32);evidence=[];used=[]
    records=[json.loads(s) for s in (source/'observations.jsonl').read_text().splitlines() if s.strip()]
    parts=[];part_masks={};by_key={(r['step'],r['camera']):r for r in records}
    for fit_path in part_fits or []:
        fit_path=Path(fit_path);fit=json.loads(fit_path.read_text())
        if fit.get('GT_read') is not False or fit.get('sensor_depth_used') is not False or not fit.get('accepted_observation_fit'):
            raise ValueError('Part repair requires a validated RGB fit with no GT/sensor depth')
        if fit.get('initial_geometry_sha256')!=hashlib.sha256((source/'vision/initial_geometry.json').read_bytes()).hexdigest():raise ValueError('Part fit belongs to a different initial object frame')
        for line in (fit_path.parent/'observations.jsonl').read_text().splitlines():
            rec=json.loads(line);key=(rec['step'],rec['camera']);current=by_key.get(key)
            if current is None or hashlib.sha256(Path(rec['rgb']).read_bytes()).digest()!=hashlib.sha256(Path(current['rgb']).read_bytes()).digest():raise ValueError('Part RGB evidence is absent from current acquired prefix')
            a=np.linalg.inv(transform(rec['object_pos_xyz'],rec['object_quat_wxyz']))@transform(rec['camera_pos_xyz'],rec['camera_quat_wxyz'])
            b=np.linalg.inv(transform(current['object_pos_xyz'],current['object_quat_wxyz']))@transform(current['camera_pos_xyz'],current['camera_quat_wxyz'])
            if not np.allclose(a,b,atol=1e-6):raise ValueError('Part fit calibration changed; refit the part')
            part_masks.setdefault(key,[]).append(np.load(rec['mask_npy']).astype(bool))
        parts.append(dict(fit,fit_path=str(fit_path.resolve())))
    snapshot=source/'snapshot.json'
    clean_keys=None
    if snapshot.exists():
        declaration=json.loads(snapshot.read_text())
        if 'clean_reference_keys' not in declaration:raise ValueError('Snapshot must declare clean silhouette reference keys')
        clean_keys={tuple(k) for k in declaration['clean_reference_keys']}
    for r in records:
        if r.get('phase') not in reference_phases or not r.get('tracking_valid'):continue
        if clean_keys is not None and (r['step'],r['camera']) not in clean_keys:continue
        if r.get('object_pose_source') not in ('visual_tracking','visually_validated_hand_prior','calibrated_multiview_initialization','visual_static_reference_consensus'):
            raise ValueError('Refuse unknown or oracle object pose source')
        if r.get('depth_npy'):raise ValueError('This baseline is strictly RGB')
        if any(word in r.get('mask_source','') for word in ('semantic','renderer')):raise ValueError('Refuse oracle segmentation')
        mask=np.load(r['mask_npy']).astype(bool);h,w=mask.shape
        part_added=0
        for part_mask in part_masks.get((r['step'],r['camera']),[]):
            part_added+=int((part_mask&~mask).sum());mask|=part_mask
        if silhouette_mask_rejection(mask) is not None:continue
        filled=0
        if mask_hole_max_pixels:mask,filled=repair_tiny_mask_holes(mask,mask_hole_max_pixels)
        sdf=cv2.distanceTransform(mask.astype(np.uint8),cv2.DIST_L2,5)-cv2.distanceTransform((~mask).astype(np.uint8),cv2.DIST_L2,5)
        object_pose=transform(r['object_pos_xyz'],r['object_quat_wxyz']);camera_pose=transform(r['camera_pos_xyz'],r['camera_quat_wxyz'])
        camera_in_object=np.linalg.inv(object_pose)@camera_pose
        fx,fy,cx,cy=r['intrinsics']
        for start in range(0,len(points),20000):
            end=min(start+20000,len(points));pc=(points[start:end]-camera_in_object[:3,3])@camera_in_object[:3,:3]
            uv=pc[:,:2]/np.maximum(pc[:,2,None],1e-6)*[fx,fy]+[cx,cy]
            x,y=uv.astype(np.float32).T
            sampled=cv2.remap(sdf,x.reshape(-1,1),y.reshape(-1,1),cv2.INTER_LINEAR,borderMode=cv2.BORDER_CONSTANT,borderValue=-1000).ravel()
            # Half a native image pixel handles rasterization uncertainty. It
            # is not a free scale parameter or a fitted GT-dependent threshold.
            metric=(sampled+.5)*pc[:,2]/max(fx,fy)
            metric[pc[:,2]<=.01]=-.1
            field[start:end]=np.minimum(field[start:end],metric)
        used.append(r)
        evidence.append({'step':r['step'],'camera':r['camera'],'mask_sha256':hashlib.sha256(Path(r['mask_npy']).read_bytes()).hexdigest(),
            'mask_area_pixels':int(mask.sum()),'RGB_validated_part_mask_added_pixels':part_added,'filled_internal_raster_hole_pixels':filled,'pose_source':r['object_pose_source']})
    if len(used)<2:raise ValueError('Need at least two calibrated clean silhouettes')
    mvs_report=None
    silhouette_field=field.copy() if parts else None
    if mvs_directory is not None:
        from geometry.rgb_mvs_constraints import carve_rgb_mvs
        protocol=json.loads((Path(mvs_directory)/'protocol.json').read_text())
        digest=protocol.get('source_observations_sha256')
        if digest and digest!=hashlib.sha256((source/'observations.jsonl').read_bytes()).hexdigest():
            raise ValueError('MVS observations differ from the current frozen source')
        mvs_report=carve_rgb_mvs(points,field,mvs_directory,voxel,fusion_rule,used if silhouette_consistent_depth else None,require_fused_support)
    for part in parts:
        center=np.asarray(part['center_object_m']);rotation=np.asarray(part['rotation_part_to_object']);radii=np.asarray(part['radii_m'])
        if not np.isfinite(radii).all() or np.any(radii<=0):raise ValueError('Invalid fitted part dimensions')
        local=(points-center)@rotation
        implicit=(1-np.linalg.norm(local/radii,axis=1))*radii.min()
        # Restore only this explicitly fitted part, within observed whole-object
        # silhouettes. Other regions retain the measured mesh and uncertainty.
        field=np.maximum(field,np.minimum(implicit,silhouette_field))
    volume=gaussian_filter(field.reshape(shape),.6)
    if volume.max()<=0:raise ValueError('Clean calibrated silhouettes have no consistent volume')
    # Force an explicitly closed candidate; all grid-border contact is reported.
    border_inside=int(sum(np.count_nonzero(np.take(volume,index,axis=axis)>0) for axis in range(3) for index in (0,-1)))
    for axis in range(3):
        for index in (0,-1):
            sl=[slice(None)]*3;sl[axis]=index;volume[tuple(sl)]=-.01
    verts,faces,_,_=marching_cubes(volume,level=0,spacing=(voxel,)*3,allow_degenerate=False)
    # Marching cubes already shares topological vertices. Trimesh's automatic
    # coordinate merge can collapse distinct near-contact vertices and create
    # non-manifold holes (observed on clean RGB teddy silhouettes).
    mesh=trimesh.Trimesh(verts+lower,faces,process=False);mesh.fix_normals(multibody=True)
    # Near-degenerate marching-cubes contacts may make the mesh non-watertight,
    # in which case trimesh does not necessarily resolve global orientation.
    # Signed positive-inside geometry must have outward-facing surfaces for RGB
    # visibility and texture projection, independent of any reference asset.
    if mesh.volume<0:mesh.invert()
    report={'method':'native_RGB_calibrated_silhouette_signed_distance_intersection','voxel_m':voxel,'native_pixel_margin':.5,
        'signed_field_smoothing_sigma_voxels':.6,'input_views':evidence,'held_images_used_for_hard_carving':sum(r.get('phase')=='held' for r in used),
        'grid_shape':shape,'grid_border_inside_voxels':border_inside,'vertices':len(mesh.vertices),'faces':len(mesh.faces),
        'height_constraint':'RGB-triangulated initialization envelope plus 4 mm uncertainty' if constrain_height else '20 mm expanded silhouette-only envelope',
        'signed_volume_m3':float(mesh.volume),'source_GT_read':False,'sensor_depth_used':False,
        'learned_or_measured_depth_used':bool(mvs_report and mvs_report.get('learned_depth_used')),'category_symmetry_prior':False,
        'rgb_stereo_constraints':mvs_report,
        'RGB_fitted_local_parts':parts,
        'mask_hole_max_pixels':mask_hole_max_pixels,'mask_hole_max_diameter_pixels':5 if mask_hole_max_pixels else 0,
        'limitations':'Visual hull cannot recover unobserved concavities, back detail or texture. This is a geometric initializer, not evidence of completed reconstruction.'}
    return mesh,used,report
