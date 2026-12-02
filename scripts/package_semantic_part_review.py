"""Source-photo / hypothesis-mask / actual-group review, with no reference CAD.

This packages evidence for review; it deliberately does not turn a proposal's
own masks into an independent semantic acceptance score.
"""
from _bootstrap import ROOT
from project_paths import WORKSPACE
import argparse
import hashlib
import json
import re
import sys
from pathlib import Path

import imageio.v2 as imageio
import numpy as np
from PIL import Image, ImageDraw
import trimesh

from evaluate_parts import obj_parts


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--partition', type=Path, required=True)
    parser.add_argument('--inputs', type=Path, required=True)
    parser.add_argument('--hypotheses', type=Path, help='Original image hypotheses if reviewing a later label-only variant')
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    hypotheses = args.hypotheses or args.partition
    proposal = json.loads((hypotheses / 'proposal.json').read_text())
    partition = json.loads((args.partition / 'partition.json').read_text())
    views = {v['id']: v for v in json.loads((args.inputs / 'cameras.json').read_text())['views']}
    parts = obj_parts(args.partition / 'mesh.obj')
    names = list(parts)
    mesh = trimesh.util.concatenate(list(parts.values()))
    face_groups = np.concatenate([np.full(len(part.faces), i) for i, part in enumerate(parts.values())])
    sys.path.insert(0, str(WORKSPACE / 'omnisugar/software/open3d-baseline-py311'))
    import open3d as o3d
    om = o3d.geometry.TriangleMesh(o3d.utility.Vector3dVector(mesh.vertices), o3d.utility.Vector3iVector(mesh.faces))
    scene = o3d.t.geometry.RaycastingScene()
    scene.add_triangles(o3d.t.geometry.TriangleMesh.from_legacy(om))
    cached = {}

    def render(view_id):
        if view_id in cached:
            return cached[view_id]
        v = views[view_id]
        pose = np.eye(4)
        pose[:3, :3] = v['camera_rotation_ros_to_object']
        pose[:3, 3] = v['camera_position_object']
        fx, fy, cx, cy = v['intrinsics']
        intr = np.array([[fx, 0, cx], [0, fy, cy], [0, 0, 1]])
        rays = o3d.t.geometry.RaycastingScene.create_rays_pinhole(intr, np.linalg.inv(pose), v['width'], v['height'])
        hit = scene.cast_rays(rays)
        valid = np.isfinite(hit['t_hit'].numpy())
        ids = hit['primitive_ids'].numpy()[valid]
        labels = np.full(valid.shape, -1)
        labels[valid] = face_groups[ids]
        shade = np.ones(valid.shape)
        shade[valid] = .55 + .45 * np.abs(mesh.face_normals[ids] @ pose[:3, 2])
        cached[view_id] = labels, shade
        return cached[view_id]

    rows = []
    tile = 384
    writer = imageio.get_writer(args.output / 'semantic_parts_review.mp4', fps=6, codec='libx264', quality=8, macro_block_size=1)
    for index, part in enumerate(proposal['parts']):
        # Export sanitizes/truncates human-authored names. The stable index is
        # the identity, not a reconstructed unsanitized display string.
        matches = [name for name in names if name.startswith(f"part_{index:02d}_")]
        if len(matches)>1:
            raise ValueError('Ambiguous mesh identity: ' + part['name'])
        # A requested deletion, or a hypothesis with no assigned triangles,
        # still needs an honest review card. Do not invent replacement geometry
        # or reject the entire edit because its old identity is now absent.
        present=bool(matches)
        name=matches[0] if present else f'part_{index:02d}_'+re.sub('[^A-Za-z0-9_]','_',part['name'])[:40]
        seeds = [v for v in part['views'] if views[v['view_id']].get('pose_overlap_accepted') is not False][:3]
        if not seeds:raise ValueError('No accepted estimated camera for this group; do not send blank evidence to a judge')
        sheet = Image.new('RGB', (tile * 3, 120 + tile * 3), 'white')
        detail = Image.new('RGB', sheet.size, 'white')
        detail_draw = ImageDraw.Draw(detail)
        detail_draw.text((12, 8), name + ' | LOCAL EVIDENCE', fill='black')
        detail_draw.text((12, 29), 'Same native-pixel crop in all columns; display resizing adds no measured detail.', fill='black')
        detail_draw.text((12, 50), 'Also inspect the full-frame overview for distant leaked faces. Masks are hypotheses.', fill='black')
        draw = ImageDraw.Draw(sheet)
        draw.text((12, 8), name, fill='black')
        draw.text((12, 29), 'Hypothesis: ' + part.get('evidence_status', 'unspecified') + ' | Semantic acceptance: NOT ASSESSED', fill='black')
        draw.text((12, 50), 'Same estimated camera, same full-image framing. Red = proposed/assigned target. No CAD reference.', fill='black')
        if not present:
            draw.text((12, 70), 'No exported triangles for this hypothesis (absent or deleted).', fill='black')
        for col, title in enumerate(['Acquired photo', 'Proposed image mask', 'Actual exported group (others grey)']):
            draw.text((col * tile + 12, 93), title, fill='black')
            detail_draw.text((col * tile + 12, 93), title, fill='black')
        evidence = []
        for row, seed in enumerate(seeds):
            view_id = seed['view_id']
            v = views[view_id]
            photo_path = args.inputs / v['image']
            photo = np.asarray(Image.open(photo_path).convert('RGB'))
            mask_path = hypotheses / 'part_masks' / f'part_{index:02d}_view_{view_id:02d}.npy'
            mask = np.load(mask_path).astype(bool) if mask_path.exists() else np.zeros(photo.shape[:2], dtype=bool)
            if mask.shape != photo.shape[:2]:
                raise ValueError('Mask/photo dimensions differ')
            overlay = photo.copy()
            overlay[mask] = .45 * overlay[mask] + .55 * np.array([230, 50, 40])
            labels, shade = render(view_id)
            pixels = np.full(photo.shape, 248, dtype=np.uint8)
            visible = labels >= 0
            pixels[visible] = (180 * shade[visible, None]).astype(np.uint8)
            selected = labels == names.index(name) if present else np.zeros(labels.shape,dtype=bool)
            pixels[selected] = (np.array([235, 60, 40]) * shade[selected, None]).astype(np.uint8)
            y, x = np.where(mask if mask.any() else selected)
            if len(x):
                cx, cy = (int(x.min()) + int(x.max())) / 2, (int(y.min()) + int(y.max())) / 2
                side = max(48, int(1.5 * max(np.ptp(x) + 1, np.ptp(y) + 1)))
                box = (max(0, int(cx-side/2)), max(0, int(cy-side/2)),
                       min(photo.shape[1], int(cx+side/2)+1), min(photo.shape[0], int(cy+side/2)+1))
            else:
                box = (0, 0, photo.shape[1], photo.shape[0])
            for col, im in enumerate([photo, overlay, pixels]):
                sheet.paste(Image.fromarray(im).resize((tile, tile), Image.Resampling.LANCZOS), (col * tile, 120 + row * tile))
                crop = Image.fromarray(im).crop(box)
                crop.thumbnail((tile, tile), Image.Resampling.LANCZOS)
                # Preserve native pixel scale for small features; show an explicit
                # display enlargement when the crop would otherwise be tiny.
                factor = min(tile / crop.width, tile / crop.height)
                crop = crop.resize((int(crop.width*factor), int(crop.height*factor)), Image.Resampling.NEAREST)
                detail.paste(crop, (col*tile+(tile-crop.width)//2, 120+row*tile+(tile-crop.height)//2))
            detail_draw.text((12, 124+row*tile), f'view {view_id}; native crop {box}', fill='black')
            draw.text((12, 124 + row * tile), f'view {view_id}', fill='black')
            if not mask_path.exists():
                draw.text((tile + 12, 124 + row * tile), 'No retained hypothesis mask', fill='black')
            evidence.append(dict(view_id=view_id, native_crop_xyxy=list(box), photo_sha256=hashlib.sha256(photo_path.read_bytes()).hexdigest(),
                                 mask_sha256=hashlib.sha256(mask_path.read_bytes()).hexdigest() if mask_path.exists() else None))
        path = args.output / f'part_{index:02d}.jpg'
        sheet.save(path, quality=94)
        detail_path=args.output / f'part_{index:02d}_detail.jpg'
        detail.save(detail_path, quality=94)
        for _ in range(12):
            writer.append_data(np.asarray(sheet))
        for _ in range(12):
            writer.append_data(np.asarray(detail))
        rows.append(dict(name=name, description=part['description'], evidence_status=part.get('evidence_status'),
                         exported_geometry_present=present,
                         evidence=evidence, review_image=path.name, detail_review_image=detail_path.name, semantic_acceptance=None))
    writer.close()
    # Geometry edits invalidate the old partition face counts/areas. Compute
    # coverage on the actual export, retaining only the identity hypotheses.
    total_area = sum(p.area for p in parts.values())
    reviewed={r['name'] for r in rows}
    unresolved_area = sum(p.area for name,p in parts.items() if name not in reviewed)
    from sensing.unresolved_component_evidence import unresolved_card
    unassigned=unresolved_card(names,reviewed,views,args.inputs,args.output,render)
    result = dict(source=str(args.partition), hypothesis_source=str(hypotheses), source_mesh_sha256=hashlib.sha256((args.partition / 'mesh.obj').read_bytes()).hexdigest(),
                  GT_read=False, API_calls=0, semantic_reference_frozen=False, semantic_acceptance=None,
                  proposal_count=len(rows), unresolved_surface_area_fraction=unresolved_area / total_area,
                  area_source='actual_exported_triangles',
                  scope='Development evidence packet; proposal masks are not independent labels. Review geometry, semantic ownership and editing separately.',
                  parts=rows+([unassigned] if unassigned else []),unassigned_surface=unassigned,
                  uncertainty=proposal.get('uncertainty'))
    (args.output / 'manifest.json').write_text(json.dumps(result, indent=2) + '\n')
    print(json.dumps({k: result[k] for k in ['proposal_count', 'unresolved_surface_area_fraction', 'semantic_acceptance']}))


if __name__ == '__main__':
    main()
