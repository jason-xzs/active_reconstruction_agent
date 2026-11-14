"""Create mesh/render comparison figures and a video from saved frames."""
from __future__ import annotations
import argparse
import json
from pathlib import Path
import imageio.v2 as imageio
import matplotlib.pyplot as plt
import trimesh
import numpy as np
from PIL import Image, ImageDraw
from mpl_toolkits.mplot3d.art3d import Poly3DCollection

ROOT = Path(__file__).resolve().parents[2]


def load_reference(object_name: str, scale: float = 1.0, reference_mesh=None) -> trimesh.Trimesh:
    """Preserve the OBJ's material colors; never infer prediction colors from GT."""
    source = Path(reference_mesh) if reference_mesh else ROOT / "assets" / ({"cube":"textured_cube.obj", "doll":"toy_doll.obj", "teddy":"scanned_teddy/teddy.obj"}[object_name])
    scene = trimesh.load(source, force="scene", process=False)
    parts = []
    for node in scene.graph.nodes_geometry:
        transform, name = scene.graph[node]
        mesh = scene.geometry[name].copy()
        if getattr(mesh.visual, "kind", None) == "texture" and getattr(mesh.visual, "uv", None) is not None:
            mesh.visual = mesh.visual.to_color()
            mesh.apply_transform(transform);mesh.apply_scale(scale);parts.append(mesh)
            continue
        material = getattr(mesh.visual, "material", None)
        color = getattr(material, "diffuse", np.array([180, 180, 180, 255]))
        mesh.visual = trimesh.visual.ColorVisuals(mesh=mesh, face_colors=np.tile(color, (len(mesh.faces), 1)))
        mesh.apply_transform(transform)
        mesh.apply_scale(scale)
        parts.append(mesh)
    return trimesh.util.concatenate(parts)


def render_pair(gt: trimesh.Trimesh, pred: trimesh.Trimesh, path: Path, title: str = "", *, prediction_colors: bool = False) -> None:
    fig = plt.figure(figsize=(12, 5))
    prediction_label = "VIGA asset: generated material colors" if prediction_colors else "Reconstruction: geometry only, no texture"
    for index, (mesh, label) in enumerate(((gt, "Reference asset: original face colors"),
                                         (pred, prediction_label))):
        ax = fig.add_subplot(1, 2, index + 1, projection="3d")
        colors = mesh.visual.face_colors / 255.0 if index == 0 or prediction_colors else np.tile([0.67, 0.69, 0.72, 1.0], (len(mesh.faces), 1))
        collection = Poly3DCollection(mesh.vertices[mesh.faces], facecolors=colors,
                                     edgecolors=(0, 0, 0, 0.05), linewidths=0.1)
        ax.add_collection3d(collection)
        common_axes(ax, (gt, pred))
        ax.set_title(label)
        ax.set_axis_off()
    if title:
        fig.suptitle(title)
    fig.tight_layout()
    fig.savefig(path, dpi=160)
    plt.close(fig)


def video_fps(run: Path, frames: list[Path]) -> float:
    meta_path = run / "metadata.json"
    meta = json.loads(meta_path.read_text()) if meta_path.exists() else {}
    if frames and "rollout" in frames[0].parent.name and len(frames) > 1:
        stride = float(np.median(np.diff([int(path.stem) for path in frames])))
        return 1.0 / (float(meta.get("sim_dt", 1.0 / 120.0)) * stride)
    return 12.0


def common_axes(ax, meshes):
    bounds = np.stack([mesh.bounds for mesh in meshes])
    lo, hi = bounds[:, 0].min(axis=0), bounds[:, 1].max(axis=0)
    center = (lo + hi) / 2
    radius = float((hi - lo).max()) * 0.55
    ax.set_xlim(center[0] - radius, center[0] + radius)
    ax.set_ylim(center[1] - radius, center[1] + radius)
    ax.set_zlim(center[2] - radius, center[2] + radius)
    ax.set_box_aspect((1, 1, 1))


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--run", required=True)
    p.add_argument("--images-only", action="store_true", help="Keep the original rollout video unchanged")
    args = p.parse_args()
    run = Path(args.run)
    meta = json.loads((run / "metadata.json").read_text())
    gt = load_reference(meta["object"], float(meta.get("object_scale", 1.0)), (meta.get("asset") or {}).get("reference_mesh"))
    frame=run/'evaluation/reference_frame.json'
    if frame.exists():gt.apply_transform(json.loads(frame.read_text())['reference_to_reconstruction'])
    for suffix in ("", "_top", "_wrist"):
        path = run / f"mesh{suffix}.ply"
        if path.exists():
            render_pair(gt, trimesh.load_mesh(path, process=False), run / f"comparison{suffix}.png", suffix.lstrip("_"))
    if args.images_only:
        print(run / "comparison.png")
        return
    # The full rollout includes home, approach, close and lift. Older runs only
    # have exploration frames under ``combined``.
    frame_dir = run / "frames" / "rollout"
    if not frame_dir.exists() or not list(frame_dir.glob("*.png")):
        frame_dir = run / "frames" / "combined"
    frames = sorted(frame_dir.glob("*.png"))
    if frames:
        if frame_dir.name=='rollout':
            from runtime.recordings import rollout_stream
            rollout_stream(run)  # Persist frame-to-physics-step index before compaction.
        safety_path = run / "safety.jsonl"
        phases = {row["step"]: row["phase"] for row in
                  (json.loads(line) for line in safety_path.read_text().splitlines())} if safety_path.exists() else {}
        with imageio.get_writer(run / "rollout.mp4", fps=video_fps(run, frames), codec="libx264") as writer:
            for frame in frames:
                im = Image.open(frame).convert("RGB")
                draw = ImageDraw.Draw(im)
                draw.rectangle((0, 0, im.width, 19), fill="black")
                draw.text((6, 4), f"top | wrist     step {int(frame.stem)}     {phases.get(int(frame.stem), '')}", fill="white")
                writer.append_data(np.asarray(im))
    print(run / "rollout.mp4")

if __name__ == "__main__":
    main()
