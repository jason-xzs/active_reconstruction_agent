"""Explicitly pose-free observation package for unknown-extrinsic reconstruction."""
from pathlib import Path
import json

ALLOWED={'id','rgb','depth_npy','mask_npy','mask_source','intrinsics','intrinsics_source','source_camera','camera_purpose'}

VERIFIED_MASK_SOURCES=frozenset(('single_frame_camera_depth_plane','agent_RGB_prompts_SAM2','agent_RGB_polygon_exclusion','agent_RGB_camera_Z_interval','agent_RGB_depth_plane'))


def verified_mask_source(value):
    return value in VERIFIED_MASK_SOURCES


def reconstruction_camera_counts(records):
    counts={'top':0,'wrist_right':0}
    for record in records:
        name=record.get('source_camera')
        if name is None:  # Read old captures without rewriting historical evidence.
            name=next((n for n in counts if Path(record['rgb']).stem.endswith('_'+n)),None)
        if name in counts and record.get('camera_purpose','reconstruction')=='reconstruction':counts[name]+=1
    return counts


def load_pose_free(path):
    data=json.loads(Path(path).read_text())
    if set(data)-{'camera_extrinsics','records'}:
        raise ValueError('Extrinsic or undeclared top-level fields in pose-free input')
    if data.get('camera_extrinsics')!='unknown':raise ValueError('Must declare unknown camera extrinsics')
    if not 2<=len(data['records'])<=12:raise ValueError('Choose 2..12 bounded views')
    for r in data['records']:
        if set(r)-ALLOWED:raise ValueError('Extrinsic, object-pose or undeclared fields in pose-free input')
        if r.get('source_camera') not in (None,'top','wrist_right') or r.get('camera_purpose','reconstruction')!='reconstruction':
            raise ValueError('Grasp-only camera evidence cannot enter reconstruction')
        if r.get('intrinsics_source')!='factory_sensor_metadata':raise ValueError('Declare sensor-intrinsic provenance')
        for key in ('rgb','depth_npy','mask_npy'):
            if not Path(r[key]).is_file():raise ValueError('Missing sensor input: '+key)
    return data
