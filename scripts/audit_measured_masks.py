"""Audit retained foreground against generated geometry and current sensor depth.

No GT, API, registration correction or source-mask mutation. Agreement is
conditional on the generated mesh: this is a texture-support diagnostic.
"""
from _bootstrap import ROOT
import argparse
import hashlib
import json
from pathlib import Path
import numpy as np
import trimesh
from PIL import Image, ImageDraw
from geometry.model_ray_visibility import ModelRayVisibility
from geometry.native_photo_patch import restore_local_measured_mask
from sensing.measurement_validity import depth_pose_rejected
from sensing.vision_geometry import transform
from group_observed_components import match_records


def audit(inputs, mesh_path, output, max_views=8):
    output.mkdir(parents=True, exist_ok=False)
    cal = json.loads((inputs / 'cameras.json').read_text())
    rgbd = inputs / 'rgbd_calibration.json'
    records = json.loads(rgbd.read_text())['color_observations'] if rgbd.exists() else cal['color_observations']
    views = [cal['views'][i] for i in np.linspace(0, len(cal['views'])-1,
             min(max_views, len(cal['views'])), dtype=int)]
    mapping = match_records(views, records)
    mesh = trimesh.load(mesh_path, force='mesh', process=False)
    rays = ModelRayVisibility(mesh.vertices, mesh.faces, engine='embree')
    rows = []
    for view in views:
        rec = mapping[view['id']]
        if depth_pose_rejected(rec):
            rows.append(dict(view_id=view['id'], skipped='unapproved depth pose'))
            continue
        depth = np.load(rec['depth_npy'], allow_pickle=False)
        mask = np.load(rec['mask_npy'], allow_pickle=False).astype(bool)
        h, w = mask.shape
        world_from_object = transform(rec['object_pos_xyz'], rec['object_quat_wxyz'])
        world_from_camera = transform(rec['camera_pos_xyz'], rec['camera_quat_wxyz'])
        object_from_camera = np.linalg.inv(world_from_object) @ world_from_camera
        veto = None
        if rec.get('robot_grippers'):
            from geometry.robot_visibility import GripperVisibility
            robot = GripperVisibility(rec)
            veto = lambda points: robot.unoccluded(world_from_camera[:3, 3],
                points @ world_from_object[:3, :3].T + world_from_object[:3, 3])
        repaired, diagnostic = restore_local_measured_mask(mask, depth, [0, 0, w, h],
            rec['intrinsics'], object_from_camera, rays.first_hit_distance, veto)
        np.save(output / f"view_{view['id']}_supported_mask.npy", repaired)
        rgb_path = Path(rec['rgb'])
        rgb = np.array(Image.open(rgb_path).convert('RGB'))
        y, x = np.where(repaired | mask)
        if not len(x):
            continue
        box = [max(0, x.min()-12), max(0, y.min()-12), min(w, x.max()+13), min(h, y.max()+13)]
        original = rgb.copy(); original[~mask] = (original[~mask]*.15).astype(np.uint8)
        overlay = rgb.copy(); added = repaired & ~mask
        overlay[added] = (overlay[added]*.35 + np.array([255, 60, 0])*.65).astype(np.uint8)
        panels = [Image.fromarray(v).crop(box) for v in (rgb, original, overlay)]
        canvas = Image.new('RGB', (900, 335), 'white'); draw = ImageDraw.Draw(canvas)
        for i, (panel, label) in enumerate(zip(panels, ('Acquired RGB', 'Original foreground', 'Depth-supported omissions (orange)'))):
            panel.thumbnail((296, 295)); canvas.paste(panel, (i*300+(300-panel.width)//2, 30))
            draw.text((i*300+5, 6), label, fill='black')
        canvas.save(output / f"view_{view['id']}.jpg", quality=92)
        rows.append(dict(view_id=view['id'], camera=rec['camera'], step=rec['step'],
            rgb=str(rgb_path), rgb_sha256=hashlib.sha256(rgb_path.read_bytes()).hexdigest(),
            mask_sha256=hashlib.sha256(Path(rec['mask_npy']).read_bytes()).hexdigest(),
            added_fraction_of_supported=float(added.sum()/max(repaired.sum(), 1)),
            robot_veto=bool(rec.get('robot_grippers')), **diagnostic))
    valid = [r for r in rows if 'added_pixels' in r]
    report = dict(inputs=str(inputs), mesh=str(mesh_path),
        mesh_sha256=hashlib.sha256(mesh_path.read_bytes()).hexdigest(), views=rows,
        original_pixels=sum(r['initial_foreground_pixels'] for r in valid),
        added_pixels=sum(r['added_pixels'] for r in valid),
        API_calls=0, GT_used=False, source_masks_modified=False,
        scope='Full-image diagnostic only. Current sensor depth must agree with first generated surface within 1 mm, be connected to original foreground and pass available robot veto. Not geometry completeness, independent pose accuracy, or autonomous local repair.')
    (output / 'audit.json').write_text(json.dumps(report, indent=2)+'\n')
    print(json.dumps({k:report[k] for k in ('inputs', 'original_pixels', 'added_pixels')}), flush=True)
    return report


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--inputs', type=Path, required=True)
    p.add_argument('--mesh', type=Path, required=True)
    p.add_argument('--output', type=Path, required=True)
    p.add_argument('--views', type=int, default=8)
    a = p.parse_args()
    if a.views < 1: p.error('At least one view required')
    audit(a.inputs.resolve(), a.mesh.resolve(), a.output.resolve(), a.views)
