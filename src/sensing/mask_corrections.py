"""Causal, hash-checked RGB mask revisions; original perception logs stay intact."""
import hashlib,json
from pathlib import Path


def apply_mask_corrections(records,source,cutoff=None):
    manifest=Path(source)/'vision/mask_corrections.json'
    if not manifest.exists():return records
    report=json.loads(manifest.read_text())
    if report.get('GT_read') is not False or report.get('sensor_depth_used') is not False:raise ValueError('Untrusted mask correction provenance')
    cutoff=max((r['step'] for r in records),default=-1) if cutoff is None else cutoff
    if cutoff<report['available_after_step']:return records
    updates={(r['step'],r['camera']):r for r in report['corrections']};answer=[]
    for r in records:
        change=updates.get((r['step'],r['camera']))
        if change:
            digest=lambda path:hashlib.sha256(Path(path).read_bytes()).hexdigest()
            if digest(r['rgb'])!=change['rgb_sha256'] or digest(change['mask_path'])!=change['mask_sha256']:raise ValueError('RGB/mask correction content changed')
            if digest(r['mask_npy']) not in (change['original_mask_sha256'],change['mask_sha256']):raise ValueError('Correction does not belong to current predicted mask')
            r=dict(r,mask_npy=change['mask_path'],mask_source='SAM2.1_RGB_prediction_API_reviewed',
                mask_correction_provenance=str(manifest.resolve()))
        answer.append(r)
    return answer
