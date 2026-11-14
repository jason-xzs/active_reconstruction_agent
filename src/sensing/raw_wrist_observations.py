"""Raw two-wrist, stationary-object ablation, with no target-derived calibration.

Only raw RGB and calibrated camera poses/intrinsics are read into generation.
The frame origin is the calibrated table origin, NOT a visually estimated object
pose. Acquisition used the old robot policy; this is a reconstruction ablation,
not evidence that grasping can dispense with localization.
"""
import hashlib,json
from pathlib import Path
import numpy as np
from PIL import Image
from sensing.vision_geometry import transform,resize_intrinsics


def prepare_raw_wrist_views(source,output,count=8):
    if count<2:raise ValueError('Two-wrist ablation requires at least two views')
    rows=[json.loads(line) for line in (source/'observations.jsonl').read_text().splitlines() if line.strip()]
    records=[r for r in rows if r.get('phase')=='pregrasp' and r.get('camera') in ('wrist_left','wrist_right')]
    if {r['camera'] for r in records}!={'wrist_left','wrist_right'}:raise ValueError('Need both wrist cameras before grasp')
    records=sorted(records,key=lambda r:(r['step'],r['camera']))
    if len(records)>count:
        ids=np.unique(np.rint(np.linspace(0,len(records)-1,count)).astype(int));records=[records[i] for i in ids]
    directory=output/'inputs';directory.mkdir(parents=True,exist_ok=True)
    origin=np.array([0.,0.,.75]);views=[];provenance=[]
    for i,r in enumerate(records):
        path=Path(r['rgb']);path=path if path.is_absolute() else source/path
        raw=Image.open(path).convert('RGB');w,h=raw.size
        width=640;height=round(h*width/w);image=raw.resize((width,height),Image.Resampling.LANCZOS)
        image.save(directory/f'view_{i}.png');raw.save(directory/f'context_{i}.png')
        pose=transform(r['camera_pos_xyz'],r['camera_quat_wxyz'])
        views.append({'id':i,'image':f'view_{i}.png','raw_context':f'context_{i}.png','phase':'raw_pregrasp',
            'source_camera':r['camera'],'capture_index':r['step'],'has_measured_depth':False,
            'width':width,'height':height,'intrinsics':resize_intrinsics(r['intrinsics'],[w,h],[width,height]),
            'resize_scale_xy':[width/w,height/h],'source_size_wh':[w,h],
            'pixel_center_convention':'integer_center_half_pixel_resize',
            'camera_position_object':(pose[:3,3]-origin).tolist(),'camera_rotation_ros_to_object':pose[:3,:3].tolist(),
            'object_pose_source':'not_used_fixed_calibrated_table_frame'})
        provenance.append({'camera':r['camera'],'step':r['step'],'rgb':str(path),'sha256':hashlib.sha256(path.read_bytes()).hexdigest()})
    report={'views':views,'color_observations':[],'coordinate_system':'calibrated table frame, metres, Z up; origin is world [0,0,0.75]',
        'appearance_mode':'authored_materials','input_mode':'raw_wrist','table_frame_origin_world_m':origin.tolist(),
        'calibrated_table_z_m':0.,'input_protocol':'Raw left/right wrist RGB only. Camera calibration and table frame known. No top image, target box/mask, object pose, triangulated landmarks, estimated extents, or prior mesh supplied.',
        'task_instruction':'Reconstruct ONLY the teddy visible on the table. Raw images contain table and robots: do not model them. Infer object position, size and asymmetric parts directly from the calibrated raw views; no object-centered crop or target mask is supplied. The fixed reconstruction frame is the TABLE frame, not centered on the target. The object is stationary in these images. Author materials from observed appearance; no automatic masked texture projection is available. Do not assume bilateral symmetry. Hidden back surfaces are unknown.',
        'source_images':provenance,'selection':'All available pregrasp wrist records up to the fixed count; no masks or target-pose selection.'}
    (directory/'cameras.json').write_text(json.dumps(report,indent=2))
    return report


def prepare_processed_wrist_views(source,output,count=8):
    """Use exactly the raw ablation's selected images; estimate masks/geometry anew."""
    from sensing.visual_perception import ImagePerception
    from sensing.rgb_correspondence import RGBCorrespondence
    from sensing.vision_geometry import ray_on_plane,initial_envelope
    report=prepare_raw_wrist_views(source,output,count)
    (output/'vision').mkdir(exist_ok=True)
    perception=ImagePerception(output,'rgb','teddy bear on the table')
    rows=[json.loads(line) for line in (source/'observations.jsonl').read_text().splitlines() if line.strip()]
    by_key={(r['camera'],r['step']):r for r in rows}
    records=[];images=[];masks=[]
    allowed=('camera','camera_pos_xyz','camera_quat_wxyz','intrinsics','step','timestamp_s')
    for i,item in enumerate(report['source_images']):
        original=by_key[(item['camera'],item['step'])]
        rec={k:original[k] for k in allowed if k in original};rec['rgb']=str(output/'inputs'/f'context_{i}.png');rec['depth_npy']=None
        records.append(rec);images.append(np.asarray(Image.open(rec['rgb']).convert('RGB')))
    # Separate timestamps so each camera's grounding describes the right image.
    grounds={}
    for step in sorted({r['step'] for r in records}):
        packet=[r for r in records if r['step']==step]
        answer=perception.ground(packet)
        for r in packet:grounds[(step,r['camera'])]=answer[r['camera']]
    origin=np.array(report['table_frame_origin_world_m']);rays=[]
    for i,(rec,image) in enumerate(zip(records,images)):
        mask,_=perception.segment(rec,image,None,grounds[(rec['step'],rec['camera'])]);masks.append(mask)
        if mask.sum()<30:raise ValueError('Wrist-only segmentation did not locate the target')
        y,x=np.where(mask);rays.extend(ray_on_plane(rec,np.c_[x[::20],y[::20]],.79))
        mask_path=output/'inputs'/f'native_mask_{i}.npy';np.save(mask_path,mask)
        view=report['views'][i];size=(view['width'],view['height'])
        masked=image.copy();masked[~mask]=255
        Image.fromarray(masked).resize(size,Image.Resampling.LANCZOS).save(output/'inputs'/view['image'])
        view['mask']=f'mask_{i}.png';Image.fromarray(mask.astype(np.uint8)*255).resize(size,Image.Resampling.NEAREST).save(output/'inputs'/view['mask'])
        view['phase']='pregrasp';view['object_pose_source']='fixed_calibrated_table_frame_static_capture'
        rec.update(mask_npy=str(mask_path),object_pos_xyz=origin.tolist(),object_quat_wxyz=[1,0,0,0],
            phase='pregrasp',mask_source='SAM2.1_RGB_prediction',tracking_valid=True,sensor_mode='rgb',
            object_pose_source='fixed_calibrated_table_frame_static_capture')
    matcher=RGBCorrespondence(perception.device)
    points,audit=matcher.triangulate(records,images,masks,np.median(np.array(rays),axis=0))
    (output/'vision/wrist_triangulation.json').write_text(json.dumps({'pairs':audit,'surface_points_world_m':points.tolist()},indent=2))
    report['geometry_estimation_status']='insufficient_RGB_correspondences'
    if len(points):
        _,_,_,geometry=initial_envelope(records,masks,[None]*len(records),sparse_world=points)
        report['observed_initial_envelope']={'method':'two_wrist_RGB_visual_hull_with_calibrated_table',
            'estimated_extents_m':geometry['estimated_extents_m'],
            'estimated_bounds_object_m':(np.array(geometry['bounds_world_m'])-origin).tolist(),
            'calibrated_initial_table_plane_object_z_m':0.,'uncertainty':'Wrist-only image estimate; not ground truth or an exact shape constraint.'}
        report['initial_RGB_triangulated_surface_samples']={'xyz_object_m':np.round(points[:100]-origin,6).tolist(),
            'source':'Only these wrist images, predicted masks and calibrated camera baseline; no depth or top camera'}
        report['geometry_estimation_status']='wrist_only_estimates_available'
    report.update(input_mode='processed_wrist',appearance_mode='observed_rgb',color_observations=records,
        input_protocol='Same frozen raw left/right wrist images as raw_wrist, with newly computed Sol grounding, SAM2 masks and RGB stereo/hull estimates. Fixed table coordinates. No top image or inherited object pose/extent.',
        task_instruction='Reconstruct only the target teddy. These masks and metric estimates were derived exclusively from the supplied wrist RGB and camera calibration. The frame origin is the calibrated TABLE origin, not the target center. Fit the independent asymmetric parts to the actual views. Estimated silhouette bounds are uncertain, not a cuboid template. Hidden back surfaces remain unknown.')
    (output/'inputs/cameras.json').write_text(json.dumps(report,indent=2))
    return report
