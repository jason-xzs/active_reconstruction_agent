"""Freeze a shared calibrated RGB/mask package and a matched RGB-D track."""
from _bootstrap import ROOT
import argparse,hashlib,json,shutil
from pathlib import Path
import numpy as np
from PIL import Image,ImageDraw
from reconstruction import load_observations
from sensing.vision_geometry import transform

def main():
    p=argparse.ArgumentParser();p.add_argument('--source',type=Path,required=True);p.add_argument('--output',type=Path,required=True)
    p.add_argument('--train-ids',type=int,nargs='+',default=[0,1,2,4,5,6]);a=p.parse_args()
    source=a.source.resolve();out=a.output.resolve();out.mkdir(parents=True,exist_ok=False);(out/'inputs').mkdir()
    records=load_observations(source/'observations.jsonl')
    if len(a.train_ids)!=len(set(a.train_ids)) or any(i<0 or i>=len(records) for i in a.train_ids):
        raise ValueError('Training record IDs must be unique and in range')
    selected=[records[i] for i in a.train_ids]
    views=[];files={};cols=3;sheet=Image.new('RGB',(cols*256,((len(selected)+cols-1)//cols)*280),'white');draw=ImageDraw.Draw(sheet)
    for j,(i,r) in enumerate(zip(a.train_ids,selected)):
        name=f'view_{i}.png';rgb=np.array(Image.open(r['rgb']).convert('RGB'));mask=np.load(r['mask_npy']).astype(bool)
        rgb[~mask]=255;Image.fromarray(rgb).save(out/name);shutil.copy2(out/name,out/'inputs'/name)
        files[name]=hashlib.sha256((out/name).read_bytes()).hexdigest();h,w=mask.shape
        local=np.linalg.inv(transform(r['object_pos_xyz'],r['object_quat_wxyz']))@transform(r['camera_pos_xyz'],r['camera_quat_wxyz'])
        views.append(dict(id=i,image=name,raw_context=name,width=w,height=h,phase='pregrasp',intrinsics=r['intrinsics'],
            camera_position_object=local[:3,3].tolist(),camera_rotation_ros_to_object=local[:3,:3].tolist(),has_measured_depth=False,
            object_pose_source='known_static_fixture_calibration',source_camera='single_Isaac_fixture_camera'))
        sheet.paste(Image.fromarray(rgb).resize((256,256)),((j%cols)*256,(j//cols)*280+24));draw.text(((j%cols)*256+4,(j//cols)*280+4),f'View {i}',fill='black')
    cal=dict(coordinate_system='Metric fixed workspace frame, origin initialized from first measured foreground; Z up.',views=views,
        input_protocol=dict(RGB_only=False,static_fixture_calibration=True,robot_acquisition=False,
            measured_depth_values_supplied=False,sensor_depth_used_for_preprocessing=True,GT_mesh_input=False,
            target_GT_pose_used=False,camera_calibration_source='Exact simulator sensor extrinsics in a fixed measured workspace frame',
            shared_mask_source='Calibrated measured-depth foreground, supplied equally to every method. This is RGB+shared mask, not unassisted RGB-only.',
            pose_source='Known camera calibration in a static workspace; object frame origin from initial depth, not CAD'))
    for path in (out/'cameras.json',out/'inputs/cameras.json'):path.write_text(json.dumps(cal,indent=2))
    brief='Reconstruct the single observed object from these calibrated RGB images in its supplied metric frame. Preserve observed shape and material. Do not add unobserved manufacturing features. No CAD mesh or true semantic part list is supplied. Background is masked white using a shared foreground mask. This is a static sensor fixture, not robot active acquisition.'
    (out/'brief.txt').write_text(brief);sheet.save(out/'reference_index.png')
    for name in ('cameras.json','brief.txt','reference_index.png'):files[name]=hashlib.sha256((out/name).read_bytes()).hexdigest()
    (out/'manifest.json').write_text(json.dumps(dict(files=files,input_view_count=len(views),holdout_images_supplied=False,GT_parts_supplied=False,
        source=str(source),train_record_ids=a.train_ids,shared_mask_source=cal['input_protocol']['shared_mask_source']),indent=2))
    (out/'rgbd_calibration.json').write_text(json.dumps(dict(color_observations=selected),indent=2))
    (out/'heldout_manifest.json').write_text(json.dumps(dict(record_ids=[i for i in range(len(records)) if i not in a.train_ids],
        scope='Evaluation only. Not copied by frozen RGB package adapters.'),indent=2))
    # Evaluators receive these only after their prediction is frozen.
    (out/'evaluation').mkdir();shutil.copy2(source/'gt_mesh.ply',out/'gt_mesh.ply')
    shutil.copy2(source/'evaluation/reference_frame.json',out/'evaluation/reference_frame.json')
    meta=json.loads((source/'metadata.json').read_text());meta.update(frozen_backend_input=True)
    (out/'metadata.json').write_text(json.dumps(meta,indent=2));print(out)

if __name__=='__main__':main()
