"""Prepare a small, auditable photo edit chosen by the reconstruction Agent.

This is a code plan, not a scene mutation or an appearance verdict. The normal
executor still enforces its current appearance contract and geometry guard.
"""
import hashlib
import json
from pathlib import Path

import numpy as np
from PIL import Image

from policy.acquired_image_tool import available_records


def propose_observed_texture(output, calibration, contract, object_names, selection, source_patches, seam_leveling=False):
    out = Path(output)
    if contract.get('stage') != 'appearance':
        raise ValueError('Select a currently supported appearance edit first')
    if selection not in ('coherent', 'projected_resolution', 'global_coherent', 'depth_coherent', 'native_photo_patch'):
        raise ValueError('Unknown photo selection method')
    if type(seam_leveling) is not bool or (seam_leveling and (selection not in ('coherent','global_coherent','depth_coherent') or source_patches)):
        raise ValueError('Seam leveling requires a global coherent source assignment')
    state = json.loads((out/'checkpoint_state.json').read_text())
    names = {r['name'] for r in state['objects']}
    if (not isinstance(object_names, list) or not object_names
            or any(not isinstance(n, str) for n in object_names)
            or len(set(object_names)) != len(object_names) or not set(object_names) <= names):
        raise ValueError('Choose unique exact current mesh names')
    if not isinstance(source_patches, list) or len(source_patches) > 4:
        raise ValueError('Choose zero to four acquired photo patches')
    if source_patches and selection not in ('coherent','native_photo_patch'):
        raise ValueError('Local photo patches require coherent selection')
    if selection=='native_photo_patch' and not source_patches:
        raise ValueError('Native photo transfer requires an explicit local source patch')
    rows = available_records(calibration)
    if not rows:
        raise ValueError('No acquired photographs available')
    if selection=='depth_coherent':
        from geometry.rgb_texture_selection import depth_coherent_records
        depth_coherent_records(rows)  # Validate before offering executable code.
    patches, evidence = [], []
    for patch in source_patches:
        if set(patch) != {'observation_index', 'roi_xyxy_1000'}:
            raise ValueError('Expected observation_index and full-raw ROI')
        index = patch['observation_index']
        if type(index) is not int or not 0 <= index < len(rows):
            raise ValueError('Unknown acquired observation index')
        roi = np.asarray(patch['roi_xyxy_1000'], float)
        if (roi.shape != (4,) or not np.isfinite(roi).all() or (roi < 0).any()
                or (roi > 1000).any() or (roi[2:] <= roi[:2]).any()):
            raise ValueError('Invalid full-raw image rectangle')
        row = rows[index]
        if row.get('registration_valid') is False or not row.get('depth_npy'):
            raise ValueError('Photo patch needs registered measured depth')
        mask = np.load(row['mask_npy'], allow_pickle=False).astype(bool)
        with Image.open(row['rgb']) as im:
            w, h = im.size
        if mask.shape != (h, w):
            raise ValueError('Source mask and RGB are not aligned')
        box = roi*np.array([w, h, w, h])/1000
        x0, y0 = np.floor(box[:2]).astype(int)
        x1, y1 = np.ceil(box[2:]).astype(int)
        if not mask[y0:y1, x0:x1].any():
            raise ValueError('Source patch contains no target pixels')
        patches.append(dict(observation_index=index, roi_xyxy_1000=roi.tolist()))
        evidence.append(dict(observation_index=index, raw_xyxy=[int(x0),int(y0),int(x1),int(y1)],
            target_pixels=int(mask[y0:y1,x0:x1].sum()),
            rgb_sha256=hashlib.sha256(Path(row['rgb']).read_bytes()).hexdigest()))
    # Preserve a thin photographed feature instead of always giving large
    # and tiny triangles the same 8-pixel tile. Depth/focal length supplies
    # a sensor-pixel footprint, not a claim about absolute sensor accuracy.
    indices=sorted({p['observation_index'] for p in patches}) if patches else range(len(rows))
    from geometry.texture_sampling import resolve_texture_spacing
    density=resolve_texture_spacing([rows[i] for i in indices])
    for footprint in density.get('source_footprints',[]):
        footprint['observation_index']=indices[footprint['observation_index']]
    spacing=density['atlas_texel_m']
    # repr creates Python string literals; object names cannot become code.
    code = ('# Geometry is guarded by refresh_observed_texture and the executor.\n'
            '# Rebuilding UV layers and image/material bindings is intentional.\n'
            f'refresh_observed_texture({object_names!r}, selection={selection!r}, '
            f'source_patches={patches or None!r}, atlas_texel_m={spacing!r}'
            + (', seam_leveling=True' if seam_leveling else '') + ')\n')
    report = dict(code=code, source_patches=patches, evidence=evidence,
        texture_spacing=density,seam_leveling_requested=seam_leveling,
        source_scene_sha256=hashlib.sha256((out/'scene.blend').read_bytes()).hexdigest(),
        scene_changed=False, quality_accepted=False, GT_read=False, API_calls=0,
        instruction='Use this code in execute_and_evaluate on the current checkpoint. '
            'UV names, UV coordinates, materials and image bindings are intentionally editable. '
            'Do not add invariance assertions for them. The tool already guards geometry. '
            'Inspect the resulting local marking and surrounding transitions. '
            + ('Native transfer keeps existing used atlas pixels and requires unused storage plus fully depth-supported triangles. Unsupported charts are retained; inspect boundaries. '
               if selection=='native_photo_patch' else 'Outside a supported patch, prior appearance is rebaked and may be resampled. ')
            +
            'This does not recover albedo, missing pixels, or verify photo correspondence.')
    key = hashlib.sha256(json.dumps(report, sort_keys=True).encode()).hexdigest()[:20]
    folder = out/'observed_texture_plans'; folder.mkdir(exist_ok=True)
    (folder/(key+'.json')).write_text(json.dumps(report, indent=2))
    (folder/(key+'.py')).write_text(code)
    return {'text': [json.dumps(report)]}
