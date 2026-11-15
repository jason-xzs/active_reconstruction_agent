import numpy as np
import pytest
from sensing.measurement_validity import is_initial_depth_anchor,depth_pose_rejected
from geometry.rgb_texture_selection import texture_observation_allowed,depth_coherent_records,independent_pose_validation
from geometry.texture_sampling import measured_texture_spacing
from benchmark_frozen_reconstruction import valid_depth_records


def anchor():
    return dict(sensor_mode='rgbd',camera='top',phase='pregrasp',depth_npy='depth.npy',
        object_pose_source='calibrated_multiview_initialization',registration_valid=False,
        tracking_valid=True,target_visible=True)


def test_initial_frame_supplies_depth_and_rgb_without_fabricating_motion_validation(tmp_path):
    row=anchor();row.update(depth_npy=str(tmp_path/'depth.npy'),mask_npy=str(tmp_path/'mask.npy'),intrinsics=[1000,1000,1,1])
    np.save(row['depth_npy'],np.full((3,3),.4));np.save(row['mask_npy'],np.ones((3,3),bool))
    assert is_initial_depth_anchor(row) and not depth_pose_rejected(row)
    assert valid_depth_records({'color_observations':[row]})==[row]
    assert texture_observation_allowed(row)
    assert len(depth_coherent_records([row]))==1
    assert measured_texture_spacing([row])['atlas_texel_m']==pytest.approx(.0002)
    assert independent_pose_validation(row)['independent_holdout_pass'] is False
    assert row['registration_valid'] is False


@pytest.mark.parametrize('changed',[
    dict(phase='held'),dict(object_pose_source='visual_tracking'),
    dict(object_pose_source='visually_validated_hand_prior'),dict(tracking_valid=False),
    dict(target_visible=False),dict(sensor_mode='rgb'),dict(sensor_mode='top_rgbd',camera='wrist_right'),
])
def test_rejected_or_unobserved_pose_never_becomes_an_initial_anchor(changed):
    row=dict(anchor(),**changed)
    assert not is_initial_depth_anchor(row) and depth_pose_rejected(row)
    assert valid_depth_records({'color_observations':[row]})==[]
    assert not texture_observation_allowed(row)
    with pytest.raises(ValueError):depth_coherent_records([row])


def test_unusable_record_does_not_discard_other_supported_texture_sources():
    good=anchor();rejected=dict(good,phase='held');invisible=dict(good,target_visible=False)
    selected=depth_coherent_records([rejected,good,invisible])
    assert len(selected)==1 and selected[0]['original_source_record_index']==1
    assert selected[0]['clean_geometry_reference'] is False
