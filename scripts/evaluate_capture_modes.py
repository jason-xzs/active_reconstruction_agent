"""Evaluate top-camera and wrist-camera reconstructions from one rollout.

The simulator stores both streams for every capture.  This utility keeps the
geometry evaluator identical while filtering observations by camera, so the
top-only and wrist-only ablation is comparable without a second simulation run.
"""
from __future__ import annotations

from _bootstrap import ROOT

import argparse
import json
from pathlib import Path

import imageio.v2 as imageio

from reconstruction import convex_hull_reconstruction, load_observations, save_report
from evaluation.visualization import load_reference, render_pair, video_fps


def write_video(run: Path, camera: str, out: Path) -> None:
    combined = sorted((run / "frames/rollout").glob("*.png"))
    frames = combined or sorted((run / "frames" / camera).glob("*.png"))
    if not frames:
        return
    with imageio.get_writer(out, fps=video_fps(run, frames), codec="libx264") as writer:
        for frame in frames:
            pixels = imageio.imread(frame)
            if combined:
                half = pixels.shape[1] // 2
                pixels = pixels[:, :half] if camera == "top" else pixels[:, half:]
            writer.append_data(pixels)



def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--run", required=True, help="One simulator output directory")
    parser.add_argument("--half-extent", type=float, default=0.0475,
                        help="Cube crop half extent in metres; ignored for doll")
    args = parser.parse_args()
    run = Path(args.run)
    records = load_observations(run / "observations.jsonl")
    meta = json.loads((run / "metadata.json").read_text()) if (run / "metadata.json").exists() else {}
    object_name = meta.get("object", "unknown")
    gt_path = run / "gt_mesh.ply"
    gt = load_reference(object_name, float(meta.get("object_scale", 1.0)), (meta.get("asset") or {}).get("reference_mesh"))
    summary: dict[str, dict] = {}
    for camera in ("top", "wrist"):
        selected = [rec for rec in records if rec.get("camera") == camera]
        if not selected:
            continue
        crop = (args.half_extent + 0.005,) * 3 if object_name == "cube" else None
        try:
            mesh = convex_hull_reconstruction(selected, half_extent=crop)
        except ValueError as exc:
            # A fully occluded camera has no reconstruction; still evaluate
            # the other stream and never manufacture a mesh or a zero error.
            summary[camera] = {"frames": len(selected), "status": "insufficient_observations",
                               "error_type": type(exc).__name__}
            write_video(run, camera, run / f"rollout_{camera}.mp4")
            continue
        out_dir = run
        out_dir.mkdir(parents=True, exist_ok=True)
        report = save_report(mesh, out_dir / f"mesh_{camera}.ply", gt_path, metrics_name=f"metrics_{camera}.json")
        mesh.export(out_dir / f"mesh_{camera}.obj")
        render_pair(gt, mesh, run / f"comparison_{camera}.png", f"{camera} camera ({len(selected)} RGB-D frames)")
        write_video(run, camera, run / f"rollout_{camera}.mp4")
        summary[camera] = {"frames": len(selected), "mesh": f"mesh_{camera}.ply", **report}
    (run / "mode_metrics.json").write_text(json.dumps(summary, indent=2))
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
