"""Prepare calibrated, visible-object RGB crops for VIGA without loading GT mesh."""
import json,os
from pathlib import Path
import numpy as np
from PIL import Image, ImageDraw
from reconstruction import load_observations, quat_to_matrix_wxyz
from sensing.vision_geometry import resize_intrinsics


def view_pose_provenance_allowed(record, *, allow_static_workspace=False):
    if record.get('object_pose_source') in ('visual_tracking','visually_validated_hand_prior','calibrated_multiview_initialization','visual_static_reference_consensus'):
        return True
    from sensing.measured_depth import measurement_pose_allowed
    return bool(allow_static_workspace and record.get('object_pose_source')=='calibrated_static_workspace_frame'
        and measurement_pose_allowed(record))


def prepare_views(source: Path, output: Path, count: int = 6, *, allow_static_workspace=False) -> dict:
    if count < 1:
        raise ValueError('At least one observation is required')
    image_size=int(os.getenv('VIGA_VIEW_SIZE','320'))
    if not 128<=image_size<=1024:raise ValueError('VIGA_VIEW_SIZE must be in 128..1024')
    records = load_observations(source / 'observations.jsonl')
    from sensing.mask_corrections import apply_mask_corrections
    records=apply_mask_corrections(records,source)
    snapshot=source/'snapshot.json'
    clean_keys=None
    if snapshot.exists():
        declaration=json.loads(snapshot.read_text())
        clean_keys={tuple(k) for k in declaration['clean_reference_keys']}
    candidates = [];context_only=[];selection_audit=[]
    for rec in records:
        if not view_pose_provenance_allowed(rec,allow_static_workspace=allow_static_workspace):
            raise ValueError('Reconstruction refuses simulator/unspecified object pose provenance')
        if clean_keys is not None and rec.get('phase')=='pregrasp' and (rec['step'],rec['camera']) not in clean_keys:
            rec=dict(rec,phase='pregrasp_auxiliary')
        if 'renderer' in rec.get('mask_source','') or 'semantic' in rec.get('mask_source',''):
            raise ValueError('Reconstruction refuses simulator semantic masks')
        if rec.get('sensor_mode')=='rgb' and rec.get('depth_npy'):raise ValueError('RGB mode contains depth')
        if rec.get('sensor_mode')=='top_rgbd' and rec['camera']!='top' and rec.get('depth_npy'):raise ValueError('Wrist depth is forbidden')
        mask = np.load(rec['mask_npy']).astype(bool)
        row={'capture_index':rec['step'],'source_camera':rec['camera'],'phase':rec.get('phase','held'),
             'visible_pixels':int(mask.sum()),'route':'excluded','reason':None}
        selection_audit.append(row)
        if mask.sum() < 24:
            row['reason']='insufficient_foreground'
            continue
        clipped=mask.mean()>.65 or any((mask[0].any(),mask[-1].any(),mask[:,0].any(),mask[:,-1].any()))
        unregistered=rec.get('registration_valid') is False or not rec.get('tracking_valid',False)
        if clipped or unregistered:
            # Partial silhouettes and uncertain poses are unsuitable for
            # whole-object metric scoring, but their RAW pixels can still
            # reveal local shape/material. Do not silently erase that evidence.
            row['reason']='partial_silhouette' if clipped else 'unregistered'
            target_visible=rec.get('target_visible',rec.get('tracking_valid',False))
            if target_visible:
                row['route']='qualitative_candidate'
                context_only.append((rec,mask,row))
            else:row['reason']+=';target_not_confirmed_visible'
            continue
        rotation = quat_to_matrix_wxyz(rec['object_quat_wxyz'])
        position = (np.asarray(rec['camera_pos_xyz']) - rec['object_pos_xyz']) @ rotation
        direction = position / np.linalg.norm(position)
        row.update(route='metric_candidate',reason='not_selected_by_view_budget_or_direction')
        candidates.append((rec, mask, position, direction,row))
    if not candidates:
        raise ValueError('No usable object observations')
    # Always include the clean identity anchors before diversifying held views.
    clean=[i for i,c in enumerate(candidates) if c[0].get('phase')=='pregrasp']
    clean_top=[i for i in clean if candidates[i][0]['camera']=='top']
    clean_wrist=[i for i in clean if candidates[i][0]['camera']=='wrist_right']
    selected=[]
    # Keep a clean overview and the high-resolution identity reference. Input
    # order must not reserve a partly occluded low-resolution holding wrist.
    for group in (clean_top,clean_wrist):
        if group:selected.append(max(group,key=lambda i:candidates[i][1].sum()))
    if not selected and clean:selected=[max(clean,key=lambda i:candidates[i][1].sum())]
    held=[i for i,c in enumerate(candidates) if c[0].get('phase') != 'pregrasp']
    if held:
        newest=max(held,key=lambda i:(candidates[i][0]['step'],candidates[i][0]['camera']=='wrist_right'))
        if newest not in selected:selected.append(newest)
    if not selected:
        selected = [max(range(len(candidates)), key=lambda i: candidates[i][1].sum())]
    selected = selected[:count]
    while len(selected) < min(count, len(candidates)):
        distances = [min(np.linalg.norm(c[3] - candidates[j][3]) for j in selected)
                     if i not in selected else -1 for i, c in enumerate(candidates)]
        index = int(np.argmax(distances))
        if distances[index] < 0.02:
            break
        selected.append(index)
    directory = output / 'inputs'
    directory.mkdir(parents=True, exist_ok=True)
    semantic=[];context_cameras=set()
    for rec,mask,row in sorted(context_only,key=lambda pair:pair[0]['step'],reverse=True):
        if len(semantic)>=2:break
        if rec['camera'] in context_cameras:continue
        context_cameras.add(rec['camera']);yy,xx=np.where(mask)
        raw=Image.open(rec['rgb']).convert('RGB')
        crop=raw.crop((max(0,int(xx.min())-24),max(0,int(yy.min())-24),
            min(raw.width,int(xx.max())+25),min(raw.height,int(yy.max())+25)))
        crop.thumbnail((image_size,image_size));name=f'qualitative_{len(semantic)}.png';crop.save(directory/name)
        context_id=f'context_{len(semantic)}'
        row.update(route='qualitative_selected',context_id=context_id)
        semantic.append({'id':context_id,'image':name,'source_camera':rec['camera'],'capture_index':rec['step'],
            'reason':row['reason'],
            'role':f"Qualitative raw RGB {context_id} ({row['reason']}): inspect visible local shape, material and occlusion; the frame/mask edge is NOT an object boundary. No trusted metric pose or complete silhouette is supplied here. Never use this crop for aligned render scoring, texture projection or measured coverage; do not treat it as a numbered calibrated view."})
    views = []
    for index, chosen in enumerate(selected):
        rec, mask, position, _, row = candidates[chosen]
        row.update(route='metric_selected',reason='selected',view_id=index)
        raw = Image.open(rec['rgb']).convert('RGB')
        image = np.asarray(raw).copy()
        image[~mask] = 255
        yy, xx = np.where(mask)
        size = max(int(xx.max() - xx.min()), int(yy.max() - yy.min())) + 24
        x0 = int((xx.max() + xx.min() - size) / 2)
        y0 = int((yy.max() + yy.min() - size) / 2)
        # PIL pads outside-image regions; use white padding explicitly.
        canvas = Image.new('RGB', (size, size), 'white')
        canvas.paste(Image.fromarray(image), (-x0, -y0))
        canvas = canvas.resize((image_size, image_size), Image.Resampling.LANCZOS)
        image_name = f'view_{index}.png'
        canvas.save(directory / image_name)
        mask_canvas = Image.new('L', (size,size), 0)
        mask_canvas.paste(Image.fromarray(mask.astype('uint8')*255),(-x0,-y0))
        mask_canvas.resize((image_size,image_size),Image.Resampling.NEAREST).save(directory/f'mask_{index}.png')
        raw_name = f'context_{index}.png'
        raw.save(directory/raw_name)
        fx, fy, cx, cy = rec['intrinsics']; scale = image_size / size
        r_wo = quat_to_matrix_wxyz(rec['object_quat_wxyz'])
        r_wc = quat_to_matrix_wxyz(rec['camera_quat_wxyz'])
        world_offset=np.asarray(rec['camera_pos_xyz'])-np.asarray(rec['object_pos_xyz'])
        observed_orbit={'azimuth_deg':float(np.degrees(np.arctan2(world_offset[1],world_offset[0]))),
                        'elevation_deg':float(np.degrees(np.arctan2(world_offset[2],np.linalg.norm(world_offset[:2])))),
                        'distance_m':float(np.linalg.norm(world_offset)),
                        'origin':'calibrated object origin; robot orbit focus is the tracked observed surface centre'}
        # Sparse measured RGB-D support, not template dimensions. Keep the
        # exact image correspondence so the agent can constrain metric depth.
        depth=np.load(rec['depth_npy']) if rec.get('depth_npy') else None
        landmarks=[]
        for gy in range(6):
            for gx in range(6):
                xl=x0+gx*size/6;xh=x0+(gx+1)*size/6
                yl=y0+gy*size/6;yh=y0+(gy+1)*size/6
                use=(xx>=xl)&(xx<xh)&(yy>=yl)&(yy<yh)
                indices=np.where(use)[0]
                if len(indices)<3 or depth is None:continue
                j=indices[len(indices)//2];u,v=int(xx[j]),int(yy[j]);z=float(depth[v,u])
                if not np.isfinite(z) or z<.01:continue
                pc=np.array([(u-cx)*z/fx,(v-cy)*z/fy,z])
                po=(pc@r_wc.T+np.asarray(rec['camera_pos_xyz'])-np.asarray(rec['object_pos_xyz']))@r_wo
                landmarks.append({'pixel':[round((u-x0+.5)*scale-.5,1),round((v-y0+.5)*scale-.5,1)],
                                  'xyz_object_m':po.round(6).tolist()})
        views.append({'id': index, 'image': image_name, 'source_camera': rec['camera'],
                      'has_measured_depth':depth is not None,
                      'object_pose_source':rec['object_pose_source'],
                      'phase': rec.get('phase','held'), 'raw_context': raw_name, 'mask': f'mask_{index}.png',
                      'raw_context_crop': [x0,y0,x0+size,y0+size],
                      'resize_scale_xy':[scale,scale],'source_size_wh':[raw.width,raw.height],
                      'pixel_center_convention':'integer_center_half_pixel_resize',
                      'measured_rgbd_surface_samples':landmarks,
                      'capture_index': rec['step'], 'width': image_size, 'height': image_size,
                      'observed_world_orbit':observed_orbit,
                      'object_rotation_to_world':r_wo.tolist(),
                      'intrinsics': resize_intrinsics(rec['intrinsics'],[size,size],[image_size,image_size],[x0,y0]),
                      'camera_position_object': position.tolist(),
                      'camera_rotation_ros_to_object': (r_wo.T @ r_wc).tolist(),
                      'visible_pixels_original': int(mask.sum())})
        for key in ('RGB_pose_validation','registration_valid','tracking_confidence','clean_geometry_reference','robot_action_phase','gripper_closed'):
            if key in rec:views[-1][key]=rec[key]
        if rec.get('robot_grippers'):
            from geometry.robot_visibility import grippers_in_frame
            world_object=np.eye(4);world_object[:3,:3]=r_wo;world_object[:3,3]=rec['object_pos_xyz']
            views[-1].update(robot_grippers=grippers_in_frame(rec['robot_grippers'],world_object),robot_state_step=rec.get('robot_state_step'))
    texture_records=[candidates[i][0] for i in selected]
    from collections import Counter
    selection_summary=dict(Counter(row['route'] for row in selection_audit))
    (directory/'view_selection.json').write_text(json.dumps({'counts':selection_summary,'records':selection_audit,
        'scope':'Input routing audit, not a visibility or reconstruction-quality certificate. Qualitative views never enter metric/color records.'},indent=2))
    report = {'views': views, 'semantic_context_views':semantic,'view_selection_summary':selection_summary,
              'color_observations':texture_records, 'coordinate_system': 'object frame, metres, Z up',
              'input_protocol': 'Calibrated RGB with predicted foreground masks and measured depth samples only where declared RGB-D records provide depth. Legacy top_rgbd permits top depth only; strict single-camera rgbd may use the selected wrist depth. Camera poses come from calibration/FK; object poses are estimated from vision and validated kinematic priors. RGB-only views have no sensor depth. No source mesh supplied to VIGA',
              'visibility_warning': 'Occluded pixels are white. Missing sides are unknown, not white surfaces.'}
    if any(r.get('object_pose_source')=='calibrated_static_workspace_frame' for r in texture_records):
        report['static_workspace_diagnostic']=True
        report['input_protocol'] += ' This frozen diagnostic explicitly uses a calibrated stationary workspace frame; it is not tracked robot acquisition.'
    envelope=source/'vision/initial_geometry.json'
    if envelope.exists():
        geometry=json.loads(envelope.read_text())
        bounds=np.asarray(geometry['bounds_world_m']);origin=bounds.mean(0)
        report['observed_initial_envelope']={'method':geometry['method'],'estimated_extents_m':geometry['estimated_extents_m'],
            'estimated_bounds_object_m':(bounds-origin).tolist(),
            'calibrated_initial_table_plane_object_z_m':float(.75-origin[2]),
            'uncertainty':'Initial calibrated visual-hull envelope, not template/GT dimensions; revise with new views and account for segmentation/pose uncertainty.'}
        stereo=source/'vision/static_multiview_refinement.json'
        if not stereo.exists():stereo=source/'vision/stereo_initialization.json'
        if stereo.exists():
            points=np.array(json.loads(stereo.read_text())['surface_points_world_m']).reshape(-1,3)
            origin=np.array(geometry['bounds_world_m']).mean(0)
            report['initial_RGB_triangulated_surface_samples']={
                'xyz_object_m':np.round((points-origin)[:100],6).tolist(),
                'source':'SuperPoint+LightGlue calibrated RGB correspondences at pregrasp; not sensor or predicted depth',
                'uncertainty':'Sparse visible surface only, includes matching/calibration uncertainty; not hidden geometry or GT mesh.'}
    (directory / 'cameras.json').write_text(json.dumps(report, indent=2))
    sheet = Image.new('RGB', (320 * len(views), 344), 'white')
    for view in views:
        x = 320 * view['id']; sheet.paste(Image.open(directory / view['image']).resize((320,320),Image.Resampling.LANCZOS), (x,24))
        ImageDraw.Draw(sheet).text((x+8,6), f"view {view['id']} / {view['source_camera']} / {view['phase']}", fill='black')
    sheet.save(output / 'observations.png')
    return report
