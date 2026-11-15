import json
import numpy as np
import pytest
from PIL import Image
from harness.detail_views import select_detail,detail_action
from harness.programs import control_action


def source(tmp_path):
    p=tmp_path/'inputs';p.mkdir()
    Image.new('RGB',(100,80),'white').save(p/'view.png')
    Image.fromarray(np.full((80,100),255,np.uint8)).save(p/'mask.png')
    np.save(p/'depth.npy',np.full((80,100),.5))
    view=dict(id=0,image='view.png',mask='mask.png',source_camera='wrist_right',source_step=10,
              intrinsics=[100,100,50,40],camera_position_object=[0,0,-.5],camera_rotation_ros_to_object=np.eye(3).tolist())
    record=dict(camera='wrist_right',step=10,rgb=str(p/'view.png'),depth_npy=str(p/'depth.npy'),registration_valid=True)
    (p/'cameras.json').write_text(json.dumps({'views':[view],'color_observations':[record]}))
    return tmp_path


def test_detail_is_bound_to_actual_depth_and_moves_with_estimated_object(tmp_path):
    target=select_detail(source(tmp_path),0,[500,500],'a visible marking')
    assert target['point_object_m']==[0,0,0]
    pose=np.eye(4);pose[:3,3]=[.05,0,1.1]
    obs={'phase':'explore','estimated_object_pose':pose.tolist(),'right_camera_focal_pixels':100,
         'detail_targets':{target['target_id']:target},'acquired_object_relative_views':[{'direction_object':[1,0,0]}]}
    action=control_action(f"observe_detail('{target['target_id']}',20,10,.24,'higher sampling')",obs)
    assert action['predicted_linear_sampling_gain']>2
    assert np.linalg.norm(np.asarray(action['optical_position'])-pose[:3,3])==pytest.approx(.24)
    assert action['detail_target']['source_pixel']['pixel']==[50,40]
    obs['previous_views']=[action]
    with pytest.raises(ValueError,match='already requested'):detail_action(target,obs,20,10,.24,'repeat')


def test_detail_rejects_background_and_depth_discontinuity(tmp_path):
    p=source(tmp_path);mask=np.full((80,100),255,np.uint8);mask[40,50]=0
    Image.fromarray(mask).save(p/'inputs/mask.png')
    with pytest.raises(ValueError,match='foreground'):select_detail(p,0,[500,500],'background')
    mask[40,50]=255;Image.fromarray(mask).save(p/'inputs/mask.png')
    depth=np.full((80,100),.5);depth[40,49]=.7;np.save(p/'inputs/depth.npy',depth)
    with pytest.raises(ValueError,match='boundary'):select_detail(p,0,[500,500],'boundary')


def test_detail_cannot_bypass_sampling_or_phase_guards(tmp_path):
    target=select_detail(source(tmp_path),0,[500,500],'detail');pose=np.eye(4);pose[2,3]=1.1
    obs={'phase':'explore','estimated_object_pose':pose.tolist(),'right_camera_focal_pixels':50}
    with pytest.raises(ValueError,match='sampling'):detail_action(target,obs,20,10,.42,'no improvement')
    with pytest.raises(ValueError,match='verified'):detail_action(target,{**obs,'phase':'grasp'},20,10,.24,'premature')


def test_initial_measured_frame_can_anchor_detail_but_unregistered_held_frame_cannot(tmp_path):
    p=source(tmp_path);path=p/'inputs/cameras.json';cal=json.loads(path.read_text())
    record=cal['color_observations'][0]
    record.update(registration_valid=False,phase='pregrasp',object_pose_source='calibrated_multiview_initialization',
                  sensor_mode='rgbd',tracking_valid=True,target_visible=True)
    path.write_text(json.dumps(cal))
    assert select_detail(p,0,[500,500],'initial observed marking')['source_pose_kind']=='initial_measured_frame_anchor'
    record['phase']='held';path.write_text(json.dumps(cal))
    with pytest.raises(ValueError,match='approved'):select_detail(p,0,[500,500],'lost registration')


def test_view_id_is_not_a_texture_observation_index(tmp_path):
    from harness.detail_views import inspect_view
    p=source(tmp_path);path=p/'inputs/cameras.json';cal=json.loads(path.read_text())
    record=cal['color_observations'][0]
    cal['color_observations'].insert(0,{**record,'step':3})
    path.write_text(json.dumps(cal))
    assert inspect_view(p,0)['observation_index']==1
    assert select_detail(p,0,[500,500],'correct source')['source_pixel']['step']==10
    cal['color_observations'].append(record);path.write_text(json.dumps(cal))
    assert inspect_view(p,0)['observation_index'] is None
    with pytest.raises(ValueError,match='ambiguous'):select_detail(p,0,[500,500],'ambiguous source')
