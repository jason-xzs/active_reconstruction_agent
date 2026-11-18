"""Compare ended assets against identical acquired lit RGB, with no rendering/API.

This measures fit to training/input views, not unseen-view or albedo accuracy.
"""
import argparse
import hashlib
import json
from pathlib import Path
import numpy as np
from PIL import Image
from skimage.metrics import structural_similarity


def masked_fit(photo, rendered, mask):
    photo, rendered = np.asarray(photo, float), np.asarray(rendered, float)
    mask = np.asarray(mask, bool)
    if photo.shape != rendered.shape or photo.shape != (*mask.shape, 3):
        raise ValueError('Photo, render and mask must share the same native canvas')
    if not mask.any() or not np.isfinite(photo).all() or not np.isfinite(rendered).all():
        raise ValueError('Missing foreground or nonfinite pixels')
    mse = float(np.mean((photo[mask] - rendered[mask]) ** 2))
    # Remove the common background before SSIM so its local windows do not
    # reward background similarity or penalize irrelevant robot pixels.
    a, b = photo.copy(), rendered.copy()
    a[~mask] = b[~mask] = 1.
    _, score = structural_similarity(a, b, channel_axis=2, data_range=1., full=True)
    return dict(mask_pixels=int(mask.sum()), rgb_rmse_255=float(np.sqrt(mse)*255),
                psnr_db=float(-10*np.log10(max(mse, 1e-12))), ssim=float(score[mask].mean()))


def indexed_views(asset):
    if not (asset/'harness_asset.json').is_file():
        raise ValueError('Wait for the completed asset manifest before evaluation')
    cal = json.loads((asset/'inputs/cameras.json').read_text())
    result = {}
    for v in cal['views']:
        key = (v['source_camera'], v['source_step'])
        if key in result:
            raise ValueError('Ambiguous duplicate source view')
        image, mask = asset/'inputs'/v['image'], asset/'inputs'/v['mask']
        geometry = {k: v[k] for k in ('intrinsics', 'camera_rotation_ros_to_object', 'camera_position_object')}
        signature = (hashlib.sha256(image.read_bytes()).hexdigest(),
                     hashlib.sha256(mask.read_bytes()).hexdigest(), json.dumps(geometry, sort_keys=True))
        result[key] = (v, image, mask, signature)
    return result


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--assets', nargs='+', type=Path, required=True)
    p.add_argument('--mask-reference', type=Path,
                   help='Explicit fixed acquired-mask source, applied to every candidate when export masks differ')
    p.add_argument('--output', type=Path, required=True)
    a = p.parse_args()
    if a.output.exists():
        p.error('Use a new report path; previous evaluations are retained')
    assets = [v.resolve() for v in a.assets]
    inputs = [indexed_views(v) for v in assets]
    mask_source = indexed_views(a.mask_reference.resolve()) if a.mask_reference else inputs[0]
    shared = set(inputs[0]).intersection(*(set(v) for v in inputs[1:]))
    shared &= set(mask_source)
    if not shared:
        raise ValueError('No common acquired views')
    for key in shared:
        checks = [v[key][3] for v in inputs] + [mask_source[key][3]]
        if len({(v[0], v[2]) for v in checks}) != 1 or (
                not a.mask_reference and len({v[1] for v in checks}) != 1):
            raise ValueError(f'Photo/mask/calibration differs for {key}')
    results = []
    for asset, index in zip(assets, inputs):
        rows = []
        for key in sorted(shared):
            view, image, mask, signature = index[key]
            mask = mask_source[key][2]
            render = asset/'renders'/f"view_{view['id']}.png"
            support = np.asarray(Image.open(mask).convert('L')) > 127
            if support.sum() < 64:
                continue
            fit = masked_fit(np.asarray(Image.open(image).convert('RGB'))/255.,
                             np.asarray(Image.open(render).convert('RGB'))/255., support)
            rows.append(dict(camera=key[0], step=key[1], **fit,
                             photo_sha256=signature[0], mask_sha256=mask_source[key][3][1],
                             render_sha256=hashlib.sha256(render.read_bytes()).hexdigest()))
        if not rows:
            raise ValueError('No sufficiently visible shared view')
        results.append(dict(asset=str(asset), views=rows, total_available_views=len(index),
                            mean={k:float(np.mean([r[k] for r in rows]))
                                  for k in ('rgb_rmse_255', 'psnr_db', 'ssim')}))
    report = dict(API_calls=0, GT_used=False,
        mask_reference=str(a.mask_reference.resolve()) if a.mask_reference else 'identical masks in all input assets',
        protocol='Identical acquired RGB, foreground mask, camera and native image size; common views only, >=64 mask pixels; no alignment/resize. Per-view foreground RMSE/PSNR and SSIM, then unweighted view means. Background replaced by white in both images for SSIM windows.',
        limitation='Input-view appearance fit, not held-out generalization, albedo accuracy or complete/local acceptance. Geometry and registration errors also affect these scores.',
        evaluator_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(), results=results)
    a.output.parent.mkdir(parents=True, exist_ok=True)
    a.output.write_text(json.dumps(report, indent=2)+'\n')
    print(json.dumps([dict(asset=r['asset'], views=len(r['views']), **r['mean']) for r in results]))


if __name__ == '__main__':
    main()
