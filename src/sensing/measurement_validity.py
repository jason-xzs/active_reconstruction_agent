"""Distinguish a measured frame anchor from a rejected moving-object pose.

Pure Python so the same rule is available in Isaac, the backend and Blender.
This never upgrades the initial frame to an independent motion certificate.
"""


def is_initial_depth_anchor(record):
    mode=record.get('sensor_mode')
    return bool(mode in ('rgbd','top_rgbd') and
        (mode!='top_rgbd' or record.get('camera')=='top') and
        record.get('depth_npy') and record.get('phase')=='pregrasp' and
        record.get('object_pose_source')=='calibrated_multiview_initialization' and
        record.get('tracking_valid') is True and record.get('target_visible') is True)


def depth_pose_rejected(record):
    return record.get('registration_valid') is False and not is_initial_depth_anchor(record)
