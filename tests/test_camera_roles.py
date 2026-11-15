from runtime.camera_roles import allowed_cameras, camera_contract
from runtime.camera_roles import perception_purpose, camera_usage, DEFAULT_GRASP_CAMERAS, DEFAULT_RECONSTRUCTION_CAMERAS


def test_top_only_is_strict_before_contact_and_reconstruction_is_used_when_held():
    grasp = ("top",)
    reconstruction = ("top", "wrist_right")
    assert allowed_cameras("pregrasp", grasp, reconstruction) == ("top",)
    assert allowed_cameras("close", grasp, reconstruction) == ("top",)
    assert allowed_cameras("held", grasp, reconstruction) == reconstruction


def test_camera_contract_marks_single_sensor_depth_requirement():
    report = camera_contract(("top",), ("top", "wrist_right"))
    assert report["strict_single_camera"] is True
    assert report["depth_required_for_single_camera"] is True
    assert report["left_wrist_reconstruction_excluded"] is True


def test_observer_before_contact_still_uses_reconstruction_context():
    assert perception_purpose('pregrasp','park_observer') == 'reconstruction'
    assert perception_purpose('pregrasp','inspect_grasp') == 'reconstruction'
    assert perception_purpose('pregrasp','approach') == 'manipulation'
    assert perception_purpose('held','lift') == 'reconstruction'
    assert camera_usage(DEFAULT_GRASP_CAMERAS,DEFAULT_RECONSTRUCTION_CAMERAS) == {
        'top':'reconstruction_and_manipulation','wrist_left':'manipulation_only',
        'wrist_right':'reconstruction_only'}


def test_shared_reference_history_cannot_add_forbidden_policy_image():
    from policy.visual_context import robot_observation_images
    from pathlib import Path
    refs=[dict(camera=c,phase='pregrasp',rgb=c+'.png')
          for c in ('top','wrist_left','wrist_right')]
    for allowed in (DEFAULT_GRASP_CAMERAS,DEFAULT_RECONSTRUCTION_CAMERAS):
        images=robot_observation_images([],refs,allowed_cameras=allowed)
        assert {p.stem for p in images} == set(allowed)
