def value(record, key, default):
    if key in record:
        return record[key]
    return default


def usable(candidate):
    if value(candidate, "status", "") == "rejected":
        return False
    if not value(candidate, "accepted", True):
        return False
    projection = value(candidate, "observer_path_projection", {})
    if not value(projection, "accepted", True):
        return False
    safety = value(candidate, "path_safety", {})
    if not value(safety, "safe", True):
        return False
    evidence = value(candidate, "view_evidence", {})
    if not value(evidence, "registration_bridge_plausible", True):
        return False
    if value(evidence, "nearest_acquired_direction_deg", 180.0) < 5.0:
        return False
    return (
        "azimuth_deg" in candidate
        and "elevation_deg" in candidate
        and "distance_m" in candidate
    )


obs = get_observation()
feedback = value(obs, "reconstruction_feedback", {})
requested = value(value(feedback, "next_view", {}), "target_region", "any")
choices = []

for source_name in ["model_guided_reachable_views", "measured_robot_reachable_views"]:
    source = value(obs, source_name, {})
    for candidate in value(source, "feasible_requests", []):
        if usable(candidate):
            choices = choices + [("observe", candidate)]

hints = value(obs, "geometric_reorientation_hints", {})
if value(obs, "left_reorientation_available", False):
    for candidate in value(hints, "options", []) + value(hints, "initial_hidden_face_options", []):
        has_tilt = "holding_tilt_deg" in candidate or "tilt_deg" in candidate
        has_yaw = "holding_yaw_deg" in candidate or "yaw_deg" in candidate
        if usable(candidate) and has_tilt and has_yaw:
            choices = choices + [("turn", candidate)]

best = None
best_rank = None
for kind, candidate in choices:
    evidence = value(candidate, "view_evidence", {})
    cosine = value(evidence, "back_facing_cosine", value(candidate, "back_facing_cosine", -1.0))
    direct = False
    if requested == "initial_minus_z":
        direct = cosine > 0.0
    elif requested != "any":
        direct = value(candidate, "target_region", "any") == requested

    score = value(candidate, "repair_priority_score",
                  value(candidate, "estimated_information_score", 0.0))
    overlap = value(evidence, "predicted_reference_overlap_fraction", 0.0)
    novelty = value(evidence, "nearest_acquired_direction_deg", 0.0)
    rank = (int(direct), score, overlap, novelty)
    if best_rank is None or rank > best_rank:
        best_rank = rank
        best = (kind, candidate, direct)

assert best is not None, "No current checked novel observation or holding-turn option is available."
kind, candidate, direct = best
target = requested if direct else "any"

if direct:
    reason = (
        "Use the current checked overlapping repair view for " + requested
        + ", ranked by current repair priority. Verify achieved orientation, "
        "registration and measured visibility afterward; predicted visibility is not coverage."
    )
else:
    reason = (
        "Acquire the highest-priority checked novel overlapping bridge toward "
        + requested
        + ". Preserve visible registration features outside the holding fingers. "
        "This side view does not certify the missing region; reconsider checked "
        "holding turns using the next measured observation."
    )

if kind == "turn":
    tilt = value(candidate, "holding_tilt_deg", value(candidate, "tilt_deg", None))
    yaw = value(candidate, "holding_yaw_deg", value(candidate, "yaw_deg", None))
    reorient_and_observe(
        tilt,
        candidate["azimuth_deg"],
        candidate["elevation_deg"],
        candidate["distance_m"],
        reason,
        yaw_deg=yaw,
        target_region=target
    )
else:
    observe_object(
        candidate["azimuth_deg"],
        candidate["elevation_deg"],
        candidate["distance_m"],
        reason,
        target_region=target
    )
