"""Verified full-resolution RGB packages for the explicit Procedura-MV adapter."""
import hashlib,json,shutil
from pathlib import Path
from PIL import Image


def fixture_pose_provenance(calibration):
    protocol=calibration.get('input_protocol',{})
    if isinstance(protocol,dict) and protocol.get('static_fixture_calibration') is True:
        value=protocol.get('target_GT_pose_used')
        if type(value) is bool:
            return dict(GT_pose_used_for_generation=value,
                pose_information_scope=protocol.get('pose_source','Declared static workspace calibration'))
    return dict(GT_pose_used_for_generation=None,
        pose_information_scope='Legacy calibrated input package lacks explicit target-pose provenance; exact sensor calibration alone does not establish GT target-pose use.')


def prepare_package(source,output):
    source=Path(source);output=Path(output)
    manifest=json.loads((source/'manifest.json').read_text())
    if manifest.get('holdout_images_supplied') or manifest.get('GT_parts_supplied'):
        raise ValueError('Package contains evaluation evidence')
    for name,digest in manifest['files'].items():
        relative=Path(name)
        if relative.is_absolute() or '..' in relative.parts:raise ValueError('Unsafe package member')
        if hashlib.sha256((source/relative).read_bytes()).hexdigest()!=digest:raise ValueError('Frozen package changed: '+name)
    cal=json.loads((source/'cameras.json').read_text())
    if len(cal['views'])!=manifest['input_view_count']:raise ValueError('View count changed')
    inputs=output/'inputs';inputs.mkdir(parents=True,exist_ok=False)
    for view in cal['views']:
        if view.get('has_measured_depth') or view.get('depth_npy'):raise ValueError('RGB package contains depth')
        name=view['image']
        if name not in manifest['files']:raise ValueError('Unhashed RGB')
        if Image.open(source/name).size!=(view['width'],view['height']):raise ValueError('Calibration/image size differs')
        shutil.copy2(source/name,inputs/name)
        view['raw_context']=name
    shutil.copy2(source/'reference_index.png',output/'reference.png')
    shutil.copy2(source/'manifest.json',output/'input_manifest.json')
    brief=(source/'brief.txt').read_text()+'\nThis run uses the attached individual full-resolution views. The montage is only an index. Camera coordinates are METRES; author OpenSCAD in MILLIMETRES.\n'+json.dumps(cal,ensure_ascii=False)
    return cal,brief,{'manifest.json':hashlib.sha256((source/'manifest.json').read_bytes()).hexdigest()}
