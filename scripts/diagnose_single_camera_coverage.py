"""Measure effective single-camera coverage from recorded RGB-D observations.

The diagnosis separates frame count from usable object-relative directions.  A
frame is useful only when it has a valid registration and foreground depth;
repeated frames in one angular bin do not substitute for missing directions.
No simulator pose or target mesh is read.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

from sensing.vision_geometry import transform


def diagnose(run: Path, azimuth_bins: int = 24, elevation_bins: int = 8) -> dict:
    rows = [json.loads(line) for line in (run / "observations.jsonl").read_text().splitlines()]
    dirs = []
    records = []
    for row in rows:
        if row.get("registration_valid") is False:
            continue
        try:
            object_T_world = transform(row["object_pos_xyz"], row["object_quat_wxyz"])
            camera_T_world = transform(row["camera_pos_xyz"], row["camera_quat_wxyz"])
            relative = np.linalg.inv(object_T_world) @ camera_T_world
            direction = relative[:3, 3]
            direction = direction / np.linalg.norm(direction)
            depth = np.load(row["depth_npy"])
            mask = np.load(row["mask_npy"])
            foreground = int(np.count_nonzero(mask & np.isfinite(depth) & (depth > 0)))
        except (KeyError, OSError, ValueError, np.linalg.LinAlgError):
            continue
        if foreground == 0:
            continue
        dirs.append(direction)
        records.append({"step": row.get("step"), "camera": row.get("camera"),
                        "foreground_pixels": foreground,
                        "direction_object": direction.tolist()})
    dirs = np.asarray(dirs, dtype=float).reshape((-1, 3)) if dirs else np.empty((0, 3))
    if len(dirs):
        azimuth = (np.arctan2(dirs[:, 1], dirs[:, 0]) + 2 * np.pi) % (2 * np.pi)
        elevation = np.arcsin(np.clip(dirs[:, 2], -1, 1))
        ai = np.floor(azimuth / (2 * np.pi) * azimuth_bins).astype(int).clip(0, azimuth_bins - 1)
        ei = np.floor((elevation + np.pi / 2) / np.pi * elevation_bins).astype(int).clip(0, elevation_bins - 1)
        cells = sorted({(int(a), int(e)) for a, e in zip(ai, ei)})
        # A largest circular azimuth gap is a simple, interpretable indicator
        # of a missing side.  It is computed after collapsing elevation.
        unique_a = np.unique(ai)
        angles = np.sort(unique_a * (2 * np.pi / azimuth_bins))
        gaps = np.diff(np.r_[angles, angles[:1] + 2 * np.pi])
        max_gap_deg = float(np.degrees(gaps.max())) if len(gaps) else 360.0
        elev_min, elev_max = np.degrees(elevation.min()), np.degrees(elevation.max())
    else:
        cells, max_gap_deg, elev_min, elev_max = [], 360.0, None, None
    meta = json.loads((run / "metadata.json").read_text()) if (run / "metadata.json").exists() else {}
    return {
        "run": str(run.resolve()), "setup": meta.get("setup"),
        "allowed_camera": meta.get("allowed_camera"),
        "registered_foreground_frames": len(records),
        "raw_observation_rows": len(rows),
        "unique_angular_cells": len(cells),
        "angular_grid": {"azimuth_bins": azimuth_bins, "elevation_bins": elevation_bins,
                         "occupied_cells": cells},
        "largest_azimuth_gap_deg": max_gap_deg,
        "elevation_range_deg": [elev_min, elev_max],
        "median_foreground_pixels": float(np.median([r["foreground_pixels"] for r in records])) if records else None,
        "records": records,
        "GT_read": False, "API_calls": 0,
        "scope": "Effective registered RGB-D direction coverage. It does not prove complete surface area, texture visibility, or semantic back coverage.",
    }


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run", type=Path, nargs="+", required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    reports = [diagnose(run.resolve()) for run in args.run]
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps({"runs": reports, "comparison": {
        "frame_count_is_not_coverage": True,
        "reason": "A single camera can match a multi-camera view set only when registered object-relative directions, depth quality, pixel density and occlusion are matched.",
    }}, ensure_ascii=False, indent=2))
    print(json.dumps([{k: r[k] for k in ("run", "allowed_camera", "registered_foreground_frames", "unique_angular_cells", "largest_azimuth_gap_deg", "elevation_range_deg")} for r in reports], indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

