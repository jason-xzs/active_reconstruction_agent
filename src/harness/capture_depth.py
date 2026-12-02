"""Camera-Z evidence and explicit, model-selected filtering of saved masks."""
import hashlib
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw


def evidence_identity(record):
    return {key: hashlib.sha256(Path(record[key]).read_bytes()).hexdigest()
            for key in ('rgb', 'depth_npy', 'mask_npy')}


def load_evidence(record):
    rgb = Image.open(record['rgb']).convert('RGB')
    depth = np.load(record['depth_npy'])
    mask = np.load(record['mask_npy']).astype(bool)
    if depth.shape != mask.shape or mask.shape != (rgb.height, rgb.width):
        raise ValueError('RGB, camera-Z depth and mask shapes must agree')
    valid = np.isfinite(depth) & (depth > .02) & (depth < 4)
    return rgb, depth, mask, valid


def inspect_depth(record, output, samples=()):
    rgb, depth, mask, valid = load_evidence(record)
    values = depth[mask & valid]
    if not len(values):
        raise ValueError('No valid retained depth to inspect')
    points = np.asarray(samples, dtype=float)
    if len(points) and (points.shape != (len(points), 2) or len(points) > 8 or
                       not np.isfinite(points).all() or (points < 0).any() or (points > 1000).any()):
        raise ValueError('Use up to eight finite full-image 0..1000 sample points')
    quantiles = [0, .1, .5, .9, .95, .99, 1]
    edges = np.quantile(values, quantiles)
    palette = [(50, 100, 220), (30, 180, 220), (35, 175, 65),
               (235, 190, 20), (240, 100, 25), (190, 40, 170)]
    colors = np.full((*mask.shape, 3), 255, dtype=np.uint8)
    bands = []
    # Repeated quantiles have empty bands, not overlapping pixel ownership.
    labels = np.searchsorted(edges[1:-1], depth, side='right')
    for i, color in enumerate(palette):
        selected = mask & valid & (labels == i)
        colors[selected] = color
        bands.append(dict(near_m=float(edges[i]), far_m=float(edges[i+1]),
                          pixels=int(selected.sum()), color_rgb=color))
    ys, xs = np.where(mask)
    pad = max(10, int(max(np.ptp(xs), np.ptp(ys)) * .1))
    box = (max(0, int(xs.min())-pad), max(0, int(ys.min())-pad),
           min(rgb.width, int(xs.max())+pad+1), min(rgb.height, int(ys.max())+pad+1))
    masked = Image.fromarray(np.where(mask[..., None], np.asarray(rgb), 255).astype('uint8'))
    sheet = Image.new('RGB', (1200, 550), 'white'); draw = ImageDraw.Draw(sheet)
    for i, (title, panel) in enumerate(zip(
            ['Raw source crop', 'Retained RGB crop', 'Retained camera-Z layers'],
            [rgb.crop(box), masked.crop(box), Image.fromarray(colors).crop(box)])):
        panel.thumbnail((390, 390), Image.Resampling.NEAREST)
        sheet.paste(panel, (400*i, 30)); draw.text((400*i+5, 8), title, fill='black')
    for i, band in enumerate(bands):
        x, y = (i % 3)*400+5, 430+(i//3)*30
        draw.rectangle((x, y, x+15, y+15), fill=tuple(band['color_rgb']))
        draw.text((x+22, y), f"{band['near_m']:.4f} to {band['far_m']:.4f} m; {band['pixels']} pixels", fill='black')
    draw.text((5, 505), 'Depth colors are per-view quantile bands, NOT object/background labels. Sample coordinates use the FULL source image.', fill='black')
    sheet.save(output)
    samples_out = []
    intrinsics=np.asarray(record['intrinsics'],dtype=float) if record.get('intrinsics') is not None else None
    if intrinsics is not None:
        if intrinsics.shape==(3,3):fx,fy,cx,cy=intrinsics[0,0],intrinsics[1,1],intrinsics[0,2],intrinsics[1,2]
        elif intrinsics.shape==(4,):fx,fy,cx,cy=intrinsics
        else:raise ValueError('Invalid factory intrinsics')
        if not np.isfinite([fx,fy,cx,cy]).all() or min(fx,fy)<=0:raise ValueError('Invalid factory intrinsics')
    for point in points:
        x, y = np.minimum((point/1000 * [rgb.width, rgb.height]).astype(int), [rgb.width-1, rgb.height-1])
        z = float(depth[y, x])
        samples_out.append(dict(pixel_xy_1000=point.tolist(), camera_z_m=z if np.isfinite(z) else None,
                                valid_depth=bool(valid[y,x]), retained=bool(mask[y,x]),
                                camera_xyz_m=[float((x-cx)*z/fx),float((y-cy)*z/fy),z] if valid[y,x] and intrinsics is not None else None))
    distances=[dict(sample_indices=[i,j],distance_m=float(np.linalg.norm(np.array(a['camera_xyz_m'])-b['camera_xyz_m'])))
        for i,a in enumerate(samples_out) for j,b in enumerate(samples_out) if i<j and a['camera_xyz_m'] is not None and b['camera_xyz_m'] is not None]
    return dict(view_id=record['id'], depth_kind='camera-Z metres, no extrinsics',
                valid_retained_pixels=len(values), invalid_retained_pixels=int((mask & ~valid).sum()),
                quantile_depth_m={str(q): float(z) for q,z in zip(quantiles,edges)}, bands=bands,
                samples=samples_out, crop_xyxy_1000=(np.array(box)/[rgb.width,rgb.height,rgb.width,rgb.height]*1000).tolist(),
                same_camera_point_distances=distances,
                measurement_scope='Distances between agent-selected visible samples in this camera frame, not a full object bounding box. Different views have unrelated unknown extrinsics.',
                evidence_sha256=evidence_identity(record),
                instruction='Compare RGB with depth layers and sample object/background pixels before choosing any bounds. Depth alone does not identify a part. Do not discard an object surface merely because it lies in a far layer.')


def filter_depth(record, near_m, far_m, polygon=None):
    _, depth, mask, valid = load_evidence(record)
    if not np.isfinite([near_m, far_m]).all() or not 0 <= near_m < far_m <= 4:
        raise ValueError('Use finite camera-Z bounds in metres: 0 <= near < far <= 4')
    region = np.ones(mask.shape, dtype=bool)
    if polygon is not None:
        points = np.asarray(polygon, dtype=float)
        if points.ndim != 2 or points.shape[1] != 2 or not 3 <= len(points) <= 20 or not np.isfinite(points).all() or (points < 0).any() or (points > 1000).any():
            raise ValueError('Use 3..20 finite full-image polygon vertices within 0..1000')
        h,w = mask.shape; selection = Image.new('1', (w,h))
        ImageDraw.Draw(selection).polygon([tuple(p) for p in points/1000*[w,h]], fill=1)
        region = np.asarray(selection, dtype=bool)
    retained = valid & (depth >= near_m) & (depth <= far_m)
    result = mask & (~region | retained)
    removed = int(mask.sum()-result.sum())
    if not removed:
        raise ValueError('Chosen depth interval removes no retained pixels')
    if result.sum() < 100:
        raise ValueError('Chosen depth interval leaves insufficient observed object pixels')
    return result, removed


def exclude_background_plane(record, samples, tolerance_m):
    """Fit only explicit background samples in camera coordinates; never use world poses."""
    rgb,depth,mask,valid=load_evidence(record)
    points=np.asarray(samples,dtype=float)
    if points.ndim!=2 or points.shape[1]!=2 or not 3<=len(points)<=8 or not np.isfinite(points).all() or (points<0).any() or (points>1000).any():
        raise ValueError('Choose 3..8 finite full-image background points in 0..1000')
    if not np.isfinite(tolerance_m) or not .0001<=tolerance_m<=.01:
        raise ValueError('Plane distance tolerance must be 0.0001..0.01 metres')
    h,w=depth.shape;xy=np.minimum((points/1000*[w,h]).astype(int),[w-1,h-1]);x,y=xy.T
    if not valid[y,x].all() or mask[y,x].any():
        raise ValueError('Use valid depth samples on visibly identified background OUTSIDE the retained object mask')
    fx,fy,cx,cy=record['intrinsics'];z=depth[y,x].astype(float)
    xyz=np.column_stack(((x-cx)*z/fx,(y-cy)*z/fy,z));center=xyz.mean(axis=0)
    _,singular,axes=np.linalg.svd(xyz-center,full_matrices=True)
    if singular[1]<max(1e-6,singular[0]*.001):raise ValueError('Background samples are collinear or too concentrated; spread them across the plane')
    normal=axes[-1];offset=float(normal@center);residual=np.abs(xyz@normal-offset)
    if residual.max()>tolerance_m/2:raise ValueError('Selected background depths do not support one plane at the requested tolerance')
    yy,xx=np.indices(depth.shape);distance=np.abs(depth*((xx-cx)/fx*normal[0]+(yy-cy)/fy*normal[1]+normal[2])-offset)
    result=mask & ~(valid & (distance<=tolerance_m));removed=int(mask.sum()-result.sum())
    if not removed:raise ValueError('Selected plane removes no retained pixels')
    if result.sum()<100:raise ValueError('Selected plane leaves insufficient observed object pixels')
    return result,dict(removed_pixels=removed,plane_normal_camera=normal.tolist(),plane_offset_camera_m=offset,
        sample_residual_max_m=float(residual.max()),sample_camera_points_m=xyz.tolist(),distance_tolerance_m=tolerance_m,
        scope='Plane fitted from model-selected measured background pixels only; no world plane, extrinsics or object geometry supplied. Near-plane object contacts may also be removed: inspect RGB/masks and compare the rebuilt surface.')
