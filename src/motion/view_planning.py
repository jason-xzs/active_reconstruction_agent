"""Reachable view candidates for the right Franka; no uncertainty-based NBV yet."""
import math


def camera_candidates(view_id: int, total_views: int) -> list[dict]:
    angle = -1.15 + 2.30 * view_id / max(total_views - 1, 1)
    candidates = []
    for suffix, delta, z in (("nominal", 0.0, 1.10), ("elevated", 0.12, 1.27), ("lower", -0.12, 1.02)):
        a = angle + delta
        candidates.append({"candidate_id": f"view_{view_id}_{suffix}",
                           "tool": "move_wrist_camera", "camera_arm": "right",
                           "camera_position": [0.34 * math.cos(a), -0.34 * math.sin(a), z],
                           "capture_after": True})
    return candidates
