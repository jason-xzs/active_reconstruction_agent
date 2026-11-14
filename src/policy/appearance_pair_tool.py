"""Native acquired/candidate crop pairs bound to the unchanged accepted scene."""
import hashlib,json,os,subprocess
from pathlib import Path
import numpy as np
from PIL import Image,ImageDraw
from policy.acquired_image_tool import available_records,inspect_acquired_image
from sensing.vision_geometry import transform


def inspect_appearance_pair(output,calibration,observation_index,roi_xyxy_1000):
    out=Path(output);scene=out/'scene.blend'
    scene_hash=hashlib.sha256(scene.read_bytes()).hexdigest()
    acquired=inspect_acquired_image(out,calibration,observation_index,roi_xyxy_1000)
    original=json.loads(acquired['text'][0]);record=available_records(calibration)[observation_index]
    object_pose=transform(record['object_pos_xyz'],record['object_quat_wxyz'])
    local=np.linalg.inv(object_pose)@transform(record['camera_pos_xyz'],record['camera_quat_wxyz'])
    w,h=original['full_raw_size_wh']
    view=dict(width=w,height=h,intrinsics=record['intrinsics'],
        camera_position_object=local[:3,3].tolist(),camera_rotation_ros_to_object=local[:3,:3].tolist(),
        object_rotation_to_world=object_pose[:3,:3].tolist(),
        initial_object_rotation_to_world=calibration['views'][0].get('object_rotation_to_world') if calibration['views'] else None)
    key=hashlib.sha256(json.dumps([scene_hash,view,original['source_rgb_sha256']],sort_keys=True).encode()).hexdigest()[:20]
    directory=out/'appearance_pair_inspections'/key;directory.mkdir(parents=True,exist_ok=True)
    camera=directory/'camera.json';camera.write_text(json.dumps(view,indent=2))
    render=directory/'render.png'
    if not render.exists():
        from policy.viga_adapter import BLENDER,ROOT
        env={**os.environ,'LD_LIBRARY_PATH':os.environ.get('BLENDER_LIBRARY_PATH','/share/personal/xiangzishang/omnisugar/envs/isaac/lib')}
        with (directory/'blender.log').open('w') as log:
            subprocess.run([str(BLENDER),'--background','--factory-startup','--threads','4','--python-exit-code','2',
                '--python',str(ROOT/'scripts/blender_render_acquired_view.py'),'--','--scene',str(scene.resolve()),
                '--camera',str(camera.resolve()),'--output',str(render.resolve())],
                env=env,stdout=log,stderr=subprocess.STDOUT,check=True,timeout=180)
    if hashlib.sha256(scene.read_bytes()).hexdigest()!=scene_hash:
        raise ValueError('Accepted scene changed during appearance inspection; request a fresh pair')
    box=tuple(original['raw_crop_xyxy'])
    raw=Image.open(record['rgb']).convert('RGB').crop(box)
    rgba=Image.open(render).convert('RGBA').crop(box)
    white=Image.new('RGBA',rgba.size,'white');white.alpha_composite(rgba)
    candidate=white.convert('RGB')
    for im in (raw,candidate):im.thumbnail((1024,1024),Image.Resampling.LANCZOS)
    pw,ph=raw.size;pair=Image.new('RGB',(pw*2,ph+28),'white')
    pair.paste(raw,(0,28));pair.paste(candidate,(pw,28));draw=ImageDraw.Draw(pair)
    draw.text((4,7),'ACQUIRED RGB',fill='black');draw.text((pw+4,7),'CURRENT ASSET',fill='black')
    suffix='_'.join(map(str,box));image=directory/f'pair_{suffix}.png';pair.save(image)
    report=dict(original,accepted_scene_sha256=scene_hash,current_asset_render=True,
        paired_identical_camera_and_crop=True,asset_modified=False,
        scope='LEFT acquired RGB; RIGHT current accepted native scene, at the same estimated camera and raw-image crop. '
              'Lighting is retained appearance, not intrinsic albedo. Robot/background may occur only in the source. '
              'This is reused-evidence inspection, not held-out validation, new acquisition, or quality acceptance. '
              'The comparison is stale after any scene change; do not use it as current acceptance.')
    (directory/f'report_{suffix}.json').write_text(json.dumps(report,indent=2))
    return {'text':[json.dumps(report)],'image':[str(image)]}
