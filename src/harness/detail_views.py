"""Bind a model-selected image pixel to measured geometry for a local view."""
import hashlib,json
from pathlib import Path
import numpy as np
from PIL import Image
from sensing.measurement_validity import is_initial_depth_anchor, depth_pose_rejected


def inspect_view(asset,view_id):
    asset=Path(asset);cal=json.loads((asset/'inputs/cameras.json').read_text())
    matches=[v for v in cal['views'] if v['id']==view_id]
    if len(matches)!=1:raise ValueError('Unknown acquired view ID')
    view=matches[0];image=asset/'inputs'/view['image']
    mask=np.asarray(Image.open(asset/'inputs'/view['mask']).convert('L'))>0
    y,x=np.where(mask)
    sources=[i for i,r in enumerate(cal.get('color_observations',[]))
             if r['camera']==view['source_camera'] and r['step']==view['source_step']]
    return {'view_id':view_id,'camera':view['source_camera'],'step':view['source_step'],
            'observation_index':sources[0] if len(sources)==1 else None,
            'image_path':str(image),'image_pixels':list(Image.open(image).size),
            'foreground_size_pixels':[int(np.ptp(x))+1,int(np.ptp(y))+1] if len(x) else [0,0],
            'instruction':'Coordinates are normalized 0..1000 in this entire image, not the review crop. Texture source_patches requires observation_index, which may differ from view_id; null means source identity is ambiguous.'}


def select_detail(asset,view_id,pixel_xy_1000,reason):
    asset=Path(asset);cal=json.loads((asset/'inputs/cameras.json').read_text())
    info=inspect_view(asset,view_id);view=next(v for v in cal['views'] if v['id']==view_id)
    xy=np.asarray(pixel_xy_1000,float)
    if xy.shape!=(2,) or not np.isfinite(xy).all() or (xy<0).any() or (xy>1000).any():
        raise ValueError('Select one finite image point in 0..1000 coordinates')
    if info['observation_index'] is None:raise ValueError('Missing or ambiguous acquired source identity')
    record=cal['color_observations'][info['observation_index']]
    if not record.get('depth_npy'):raise ValueError('Selected source has no registered depth')
    initial_anchor=is_initial_depth_anchor(record)
    if record['camera'] not in ('top','wrist_right') or depth_pose_rejected(record):
        raise ValueError('Selected source is not approved reconstruction evidence')
    depth=np.load(record['depth_npy'],allow_pickle=False)
    mask=np.asarray(Image.open(asset/'inputs'/view['mask']).convert('L'))>0
    if depth.shape!=mask.shape:raise ValueError('Depth and image coordinate grids differ')
    height,width=mask.shape;u,v=np.minimum(np.rint(xy/1000*[width,height]).astype(int),[width-1,height-1])
    if not np.isfinite(depth[v,u]) or depth[v,u]<=0:
        raise ValueError('Chosen pixel lacks measured foreground depth; select visible material')
    support_kind='original_foreground'
    if not mask[v,u]:
        # A colour-mask error must not forbid asking for a better observation
        # of that very region. This only creates an aiming hypothesis; it never
        # expands fusion/texture masks or certifies the robot/object pose.
        mesh_path=asset/'mesh.ply'
        if not mesh_path.is_file():raise ValueError('Chosen pixel lacks measured foreground depth; select visible material')
        import trimesh
        from geometry.model_ray_visibility import ModelRayVisibility
        from geometry.native_photo_patch import restore_local_measured_mask
        mesh=trimesh.load(mesh_path,force='mesh',process=False)
        rays=ModelRayVisibility(mesh.vertices,mesh.faces)
        local=np.eye(4);local[:3,:3]=view['camera_rotation_ros_to_object'];local[:3,3]=view['camera_position_object']
        veto=None
        if record.get('robot_grippers'):
            from geometry.robot_visibility import GripperVisibility
            from sensing.vision_geometry import transform
            robot=GripperVisibility(record)
            world=transform(record['object_pos_xyz'],record['object_quat_wxyz'])
            veto=lambda points:robot.unoccluded(record['camera_pos_xyz'],points@world[:3,:3].T+world[:3,3])
        supported,_=restore_local_measured_mask(mask,depth,[0,0,width,height],view['intrinsics'],local,rays.first_hit_distance,veto)
        if not supported[v,u]:raise ValueError('Chosen pixel lacks measured foreground or connected generated-surface support')
        support_kind='measured_depth_and_generated_surface_aiming_hypothesis'
    local=depth[max(0,v-1):v+2,max(0,u-1):u+2]
    valid=local[np.isfinite(local)&(local>0)]
    if len(valid)<4 or np.ptp(valid)>.004:raise ValueError('Selected pixel is on an ambiguous depth boundary')
    z=float(depth[v,u]);fx,fy,cx,cy=view['intrinsics']
    point_camera=np.array([(u-cx)*z/fx,(v-cy)*z/fy,z])
    rotation=np.asarray(view['camera_rotation_ros_to_object']);eye=np.asarray(view['camera_position_object'])
    point=rotation@point_camera+eye;direction=eye-point;direction/=np.linalg.norm(direction)
    identity={'camera':record['camera'],'step':record['step'],'pixel':[int(u),int(v)],
              'rgb_sha256':hashlib.sha256(Path(record['rgb']).read_bytes()).hexdigest()}
    target_id=hashlib.sha256(json.dumps(identity,sort_keys=True).encode()).hexdigest()[:16]
    return {'target_id':target_id,'point_object_m':point.tolist(),'source_direction_object':direction.tolist(),
            'source_pixel':identity,'source_range_m':float(np.linalg.norm(point_camera)),
            'source_focal_pixels':float(fx),'reason':str(reason),'GT_used':False,
            'target_support':support_kind,'source_mask_modified':False,
            'source_pose_kind':'initial_measured_frame_anchor' if initial_anchor else 'registered_observation',
            'scope':'One observed surface point, not a semantic-part segmentation or a successful physical capture'}


def detail_action(target,observation,azimuth_deg,elevation_deg,distance_m,reason):
    from motion.wrist_camera import orbit_pose
    if observation.get('phase')!='explore':raise ValueError('Detail acquisition requires a verified held object')
    pose=np.asarray(observation['estimated_object_pose']);point=np.asarray(target['point_object_m'])
    focus=pose[:3,:3]@point+pose[:3,3]
    a,e,d=map(float,(azimuth_deg,elevation_deg,distance_m))
    hand,quat,eye=orbit_pose(focus,a,e,d)
    camera_focal=float(observation.get('right_camera_focal_pixels',target['source_focal_pixels']))
    ratio=(camera_focal/d)/(target['source_focal_pixels']/target['source_range_m'])
    previous=[row for row in observation.get('previous_views',[]) if row.get('detail_target',{}).get('target_id')==target['target_id']]
    if previous and any(abs(row['distance_m']-d)<.02 and abs(row['azimuth_deg']-a)<5 and abs(row['elevation_deg']-e)<5 for row in previous):
        raise ValueError('Same detail capture already requested; change the actual observation')
    if ratio<1.25:raise ValueError('Detail view must improve projected sampling by at least 25 percent')
    return {'tool':'observe_object','azimuth_deg':a,'elevation_deg':e,'distance_m':d,'reason':str(reason),
            'target_region':'any','detail_target':target,'predicted_linear_sampling_gain':ratio,
            'hand_position':hand.tolist(),'hand_quaternion_wxyz':quat.tolist(),'optical_position':eye.tolist(),
            'holding_tilt_deg':observation.get('holding_tilt_deg',0),'holding_yaw_deg':observation.get('holding_yaw_deg',0)}
