"""Compare textures against a saved RGB-D validation view on common supported samples."""
from _bootstrap import ROOT
import argparse
import json
from pathlib import Path

import numpy as np
import trimesh
from PIL import Image
from runtime.result_paths import resolve_artifact, resolve_record_paths
from sensing.vision_geometry import transform


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--observation", type=Path, required=True)
    parser.add_argument("--before", type=Path, required=True)
    parser.add_argument("--after", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    source = resolve_artifact(args.observation)
    row = resolve_record_paths(json.loads(source.read_text())[0], source.parent)
    depth = np.load(row["depth_npy"])
    y, x = np.indices(depth.shape)
    valid = np.load(row["mask_npy"]).astype(bool) & (x % 4 == 0) & (y % 4 == 0)
    valid &= np.isfinite(depth) & (depth > 0)
    d = depth[valid]
    fx, fy, cx, cy = row["intrinsics"]
    camera_points = np.c_[(x[valid] - cx) * d / fx, (y[valid] - cy) * d / fy, d]
    local = np.linalg.inv(transform(row["object_pos_xyz"], row["object_quat_wxyz"])) @ transform(row["camera_pos_xyz"], row["camera_quat_wxyz"])
    points = camera_points @ local[:3, :3].T + local[:3, 3]
    observed = np.array(Image.open(row["rgb"]).convert("RGB"))[valid] / 255
    colors, supports = {}, {}
    for label, path in (("before", args.before), ("after", args.after)):
        mesh = trimesh.load(resolve_artifact(path / "mesh.obj"), force="mesh", process=False)
        nearest, distance, faces = trimesh.proximity.closest_point(mesh, points)
        supports[label] = distance <= .002
        bary = trimesh.triangles.points_to_barycentric(mesh.triangles[faces], nearest)
        uv = np.einsum("ni,nij->nj", bary, mesh.visual.uv[mesh.faces[faces]])
        colors[label] = trimesh.visual.color.uv_to_color(uv, mesh.visual.material.image)[:, :3] / 255
    common = supports["before"] & supports["after"]
    if not common.any():
        raise ValueError("No common samples within 2 mm")
    report = dict(camera=row["camera"], sampled_measured_points=len(points), common_samples=int(common.sum()),
                  support_counts={name: int(value.sum()) for name, value in supports.items()},
                  mean_absolute_RGB_error={name: float(np.abs(value[common] - observed[common]).mean()) for name, value in colors.items()},
                  scope="Texture vs native RGB on identical depth-supported points, no photometric alignment. Includes lighting; not intrinsic albedo. This view is validation, already used for geometry acceptance, not an untouched final test.",
                  GT_mesh_read=False)
    args.output.write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps(report))


if __name__ == "__main__":
    main()
