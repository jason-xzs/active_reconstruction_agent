"""Eligibility for mask-only fusion; never reuse poses after a new photograph."""
import hashlib,json
from pathlib import Path
from harness.candidate_comparison import identity,source_packet
from sensing.uncalibrated_input import load_pose_free,verified_mask_source


def reusable_poses(previous,inputs):
    if previous is None or not (Path(previous)/'source_inputs.json').is_file():return False
    records,report=source_packet(previous);new=load_pose_free(inputs)['records']
    return (report.get('input_preprocessing_verified') is True
        and [identity(r) for r in records]==[identity(r) for r in new]
        and all(verified_mask_source(r.get('mask_source')) for r in new))


def reconstruction_key(previous,inputs,reestimate=False,voxel_m=None):
    from geometry.fusion_resolution import fusion_parameters
    reuse=not reestimate and reusable_poses(previous,inputs)
    report=json.loads((Path(previous)/'report.json').read_text()) if previous is not None and (Path(previous)/'report.json').is_file() else {}
    parameters=fusion_parameters(voxel_m,report)
    pose_key=None
    if reuse:
        report=json.loads((Path(previous)/'report.json').read_text())
        values={k:report[k] for k in ('T_reference_camera','fused_view_ids','processed_intrinsics','pose_image_crops')}
        pose_key=hashlib.sha256(json.dumps(values,sort_keys=True).encode()).hexdigest()
    return reuse,(hashlib.sha256(Path(inputs).read_bytes()).hexdigest(),'reuse' if reuse else 'reestimate',pose_key,
                  tuple(sorted(parameters.items())))


def retain_source_manifest(destination,current,previous=None):
    destination=Path(destination)
    expected=json.loads((destination/'report.json').read_text())['input_manifest_sha256']
    candidates=[Path(current)]+([Path(previous)/'source_inputs.json'] if previous else [])
    for source in candidates:
        if source.is_file() and hashlib.sha256(source.read_bytes()).hexdigest()==expected:
            (destination/'source_inputs.json').write_bytes(source.read_bytes());return
    raise ValueError('Cannot publish candidate without its exact source input snapshot')
