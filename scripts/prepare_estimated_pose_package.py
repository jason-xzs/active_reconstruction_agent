"""Shared RGB package with observation-estimated poses/scale, never known extrinsics."""
from _bootstrap import ROOT
import argparse,hashlib,json,shutil
from pathlib import Path
import numpy as np
from PIL import Image
from scipy.spatial.transform import Rotation
import trimesh
from evaluation.procedura_inputs import reference_montage


def main():
    p=argparse.ArgumentParser();p.add_argument('--asset',type=Path,required=True);p.add_argument('--output',type=Path,required=True)
    p.add_argument('--native-inputs',type=Path,help='Preserve original sensor resolution; poses were estimated using internal DA3 resizing only')
    p.add_argument('--raw-rgb',action='store_true',help='Provide byte-identical original RGB; observation masks are used only for pose/scale estimation')
    a=p.parse_args();source=a.asset.resolve();out=a.output.resolve();out.mkdir(parents=True,exist_ok=False)
    if a.raw_rgb and not a.native_inputs:raise ValueError('Original RGB requires a declared native sensor manifest')
    (out/'inputs').mkdir();(out/'sensors').mkdir()
    report=json.loads((source/'report.json').read_text())
    if report['camera_extrinsics_supplied'] or not report['input_preprocessing_verified']:raise ValueError('Unknown-extrinsic provenance required')
    views=[];records=[];files={};depths=np.load(source/'processed_depths.npz')
    native=None
    if a.native_inputs:
        from sensing.uncalibrated_input import load_pose_free
        native=load_pose_free(a.native_inputs)['records']
        if len(native)!=len(report['T_reference_camera']):raise ValueError('Native sensor views must match the pose prediction inputs')
    for i,(k,t) in enumerate(zip(report['processed_intrinsics'],report['T_reference_camera'])):
        name=f'view_{i}.png'
        if native:
            r=native[i];rgb=np.array(Image.open(r['rgb']).convert('RGB'));mask=np.load(r['mask_npy']).astype(bool)
            if a.raw_rgb:shutil.copy2(r['rgb'],out/name)
            else:Image.fromarray(np.where(mask[...,None],rgb,255)).save(out/name)
            k=r['intrinsics']
        else:shutil.copy2(source/f'input_{i:02d}.png',out/name)
        shutil.copy2(out/name,out/'inputs'/name)
        width,height=Image.open(out/name).size;t=np.array(t)
        view=dict(id=i,image=name,raw_context=name,width=width,height=height,phase='observed',intrinsics=k,
            camera_position_object=t[:3,3].tolist(),camera_rotation_ros_to_object=t[:3,:3].tolist(),
            has_measured_depth=False,object_pose_source='RGB_depth_estimated_relative_pose',source_camera='observed_sensor',
            pose_overlap_accepted=i in report['fused_view_ids'])
        views.append(view);q=Rotation.from_matrix(t[:3,:3]).as_quat()
        depth=np.where(mask,np.load(native[i]['depth_npy']),0) if native else depths[f'arr_{i}']
        dp=out/'sensors'/f'{i}_depth.npy';mp=out/'sensors'/f'{i}_mask.npy'
        np.save(dp,depth);np.save(mp,depth>0)
        records.append(dict(step=i,camera='observed_sensor',rgb=str(out/name),depth_npy=str(dp),mask_npy=str(mp),
            intrinsics=k,object_pos_xyz=[0,0,0],object_quat_wxyz=[1,0,0,0],
            camera_pos_xyz=t[:3,3].tolist(),camera_quat_wxyz=[q[3],*q[:3]],
            object_pose_source='estimated_reference_frame',camera_pose_source='DA3 and measured-overlap estimate',
            registration_valid=i in report['fused_view_ids'],tracking_valid=i in report['fused_view_ids']))
        files[name]=hashlib.sha256((out/name).read_bytes()).hexdigest()
    mesh=trimesh.load(source/'candidate.ply',force='mesh',process=False)
    protocol=dict(RGB_only=False,static_fixture_calibration=False,estimated_relative_poses=True,
        known_camera_extrinsics_supplied=False,robot_acquisition=False,GT_mesh_input=False,target_GT_pose_used=False,
        measured_depth_values_supplied=False,sensor_depth_used_for_preprocessing=True,
        original_RGB_bytes_preserved=a.raw_rgb,
        pose_source=report['pose_source'],shared_mask_source=report['mask_sources'],
        comparison_input='Same RGB images, masks, estimated poses and depth-derived scale. Dense depth is provided only to supported geometric backends.')
    calibration=dict(coordinate_system='Arbitrary inferred object reference; metric units. Camera poses are estimates, not known calibration.',
        views=views,input_protocol=protocol,observed_initial_envelope=dict(
            estimated_bounds_object_m=mesh.bounds.tolist(),estimated_extents_m=mesh.extents.tolist(),
            source='Observed fused surface, including uncertainty and missing hidden faces; not reference CAD dimensions'))
    for target in (out/'cameras.json',out/'inputs/cameras.json'):target.write_text(json.dumps(calibration,indent=2))
    (out/'rgbd_calibration.json').write_text(json.dumps(dict(color_observations=records,pose_source='estimated, not supplied camera extrinsics'),indent=2))
    brief=('Reconstruct ONE rigid observed object from the attached photos. Camera extrinsics were UNKNOWN; '
        'the supplied relative poses and size envelope were estimated from these same RGB-D observations and can be imperfect. '
        'Use their metric reference frame, preserve observed proportions, color and independently editable components. '
        'Do not model the robot/background or invent unobserved manufacturing joints. Label inferred hidden structure. '
        'No CAD, true target pose or true component count is supplied. All methods receive the same prepared RGB and estimated pose/scale information.')
    if a.raw_rgb:
        brief=('Reconstruct ONE rigid observed object from the attached ORIGINAL RGB photos, including visible background. '
            'Do not reconstruct the support table or background. Camera extrinsics were UNKNOWN. The supplied relative poses '
            'and metric size envelope were estimated independently from these same RGB-D observations, not by another reconstruction Agent. '
            'These estimates can be imperfect; inspect the original photographs and preserve observed proportions, colour and meaningful editable components. '
            'Do not invent manufacturing joints. Label inferred hidden structure. No CAD or true object pose/part count is supplied. '
            'The supplied dense-depth preprocessing is included in this method total cost; dense depth itself is not an input to the original RGB-only modeling tools.')
    (out/'brief.txt').write_text(brief);reference_montage(views,out).save(out/'reference_index.png')
    for name in ('cameras.json','brief.txt','reference_index.png'):files[name]=hashlib.sha256((out/name).read_bytes()).hexdigest()
    (out/'manifest.json').write_text(json.dumps(dict(files=files,input_view_count=len(views),holdout_images_supplied=False,
        GT_parts_supplied=False,source=str(source),known_camera_extrinsics_supplied=False,estimated_relative_poses=True),indent=2))
    print(json.dumps(dict(output=str(out),views=len(views),known_camera_extrinsics_supplied=False)))


if __name__=='__main__':main()
