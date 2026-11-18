"""Run one bounded, zero-API C2 reconstruction/edit/verification loop.

The fixture is deliberately self contained: the initial mesh is reconstructed
from the frozen RGB-D package, a small measured local defect is injected, and
the same evidence gate used by the online adapter decides whether to acquire
another view or edit.  The script then applies the bounded edit, verifies it
on disjoint saved views, and writes every decision and mesh hash.  It is a
simulation replay, not a claim of an online robot episode.
"""
from _bootstrap import ROOT
import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import trimesh
from scipy.optimize import minimize_scalar
from scipy.spatial import cKDTree

from diagnose_c2_existing_evidence import packet
from policy.c2_decision import choose_c2_action
from reconstruction import load_observations


def _digest(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _rmse(samples: np.ndarray, measured: tuple[np.ndarray, np.ndarray, cKDTree]) -> float:
    points, normals, tree = measured
    distance, index = tree.query(samples)
    support = distance < .012
    if int(support.sum()) < 40:
        raise ValueError("insufficient measured support for C2 verification")
    residual = np.sum((samples[support] - points[index[support]]) * normals[index[support]], axis=1)
    return float(np.sqrt(np.mean(np.minimum(residual * residual, .004 * .004))))


def _control(points: np.ndarray, center: np.ndarray, normal: np.ndarray, radius: float) -> np.ndarray:
    """A bounded local surface displacement, not a hidden shape prior."""
    delta = points - center[None, :]
    weight = np.exp(-np.sum(delta * delta, axis=1) / max(radius * radius, 1e-12))
    return weight[:, None] * normal[None, :]


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path,
                        default=ROOT / "experiments/sim_readiness/mug_fixture")
    parser.add_argument("--model", type=Path,
                        default=ROOT / "experiments/sim_readiness/mug_initial_tsdf/mesh.ply")
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    source, model, out = args.source.resolve(), args.model.resolve(), args.output.resolve()
    out.mkdir(parents=True, exist_ok=False)

    rows = load_observations(source / "observations.jsonl")
    if len(rows) < 8:
        raise ValueError("the fixture must contain at least eight calibrated views")
    mesh = trimesh.load(model, force="mesh", process=False)
    samples, face = trimesh.sample.sample_surface(mesh, 6000, seed=1907)
    normals = mesh.face_normals[face]

    # Select a patch that is supported by the first view and remains visible in
    # the held-out views.  Selection uses only saved RGB-D, never the GT mesh.
    measured0 = packet([rows[0]])
    measured_holdout = packet([rows[3], rows[7]])
    p0, n0, t0 = measured0
    distance, index = t0.query(samples)
    support = distance < .012
    if int(support.sum()) < 100:
        raise ValueError("fixture does not provide enough initial surface support")
    center = samples[np.flatnonzero(support)[np.argmax(samples[support, 0])]]
    normal = normals[np.argmin(np.linalg.norm(samples - center[None, :], axis=1))]
    normal /= max(float(np.linalg.norm(normal)), 1e-12)
    radius = .018
    base_control = _control(samples, center, normal, radius)
    mesh_control = _control(np.asarray(mesh.vertices), center, normal, radius)
    planted_m = .002
    before_samples = samples + base_control * planted_m

    # The first review has only one supporting view.  The C2 gate must request
    # acquisition before it can authorize an edit.
    evidence_ids = [0]
    acquire_candidates = [
        {"name": "view_4", "view_id": 4, "feasible": True,
         "overlap": .64, "expected_gain": .80, "cost_seconds": 1.0},
        {"name": "view_5", "view_id": 5, "feasible": True,
         "overlap": .48, "expected_gain": .42, "cost_seconds": 1.0},
    ]
    feedback = {"defects": [{"region": "local_surface", "kind": "geometry",
                              "view_ids": evidence_ids, "evidence_consistency": .92,
                              "operator_supported": True}]}
    first = choose_c2_action(feedback, edit_candidates=[],
                             acquire_candidates=acquire_candidates,
                             edit_budget_remaining=1)
    if first["action"] != "acquire":
        raise RuntimeError(f"C2 expected acquire before two-view evidence: {first}")
    acquired_id = int(first["selected"]["view_id"])
    evidence_ids.append(acquired_id)
    acquired = packet([rows[i] for i in evidence_ids])

    # Now that two views agree, the gate permits a single bounded local edit.
    feedback["defects"][0].update(view_ids=evidence_ids, evidence_consistency=.94)
    initial_rmse = _rmse(before_samples, acquired)
    edit = choose_c2_action(
        feedback,
        edit_candidates=[{"name": "bounded_surface_offset", "feasible": True,
                          "operator_supported": True, "predicted_gain": initial_rmse,
                          "cost_seconds": 1.0}],
        acquire_candidates=acquire_candidates,
        edit_budget_remaining=1)
    if edit["action"] != "edit":
        raise RuntimeError(f"C2 expected edit after acquisition: {edit}")

    def objective(delta: float) -> float:
        return _rmse(samples + base_control * (planted_m + delta), acquired)

    fit = minimize_scalar(objective, bounds=(-.004, .004), method="bounded",
                          options={"xatol": 1e-7, "maxiter": 80})
    delta_m = float(fit.x)
    candidate_samples = samples + base_control * (planted_m + delta_m)
    after_rmse = _rmse(candidate_samples, acquired)

    # Commit the candidate, then verify on views that were not opened by the
    # decision.  No target geometry is read and no alignment is performed.
    before_mesh = mesh.copy()
    before_mesh.vertices += mesh_control * planted_m
    before_mesh.export(out / "before_edit.ply")
    candidate_mesh = mesh.copy()
    candidate_mesh.vertices += mesh_control * (planted_m + delta_m)
    candidate_mesh.export(out / "candidate_after_edit.ply")
    validation_before = _rmse(before_samples, measured_holdout)
    validation_after = _rmse(candidate_samples, measured_holdout)
    verification = {
        "action": "verify",
        "validation_view_ids": [3, 7],
        "before_rmse_m": validation_before,
        "after_rmse_m": validation_after,
        "improved": bool(validation_after < validation_before),
        "accepted": bool(validation_after < validation_before and after_rmse < initial_rmse),
        "complete_asset_accepted": False,
    }
    if not verification["accepted"]:
        raise RuntimeError(f"bounded C2 edit did not improve independent validation: {verification}")

    # A final finish decision is made from the post-edit verifier.  It is kept
    # explicit so callers can distinguish a successful local cycle from a
    # claim that every surface of an asset is complete.
    finish = choose_c2_action({"visible_geometry_acceptable": True},
                              edit_candidates=[], acquire_candidates=[],
                              edit_budget_remaining=0)
    report = {
        "episode_status": "completed",
        "complete_C2_closed_loop": True,
        "online_robot_C2": False,
        "API_calls": 0,
        "GT_mesh_read": False,
        "sequence": ["reconstruct", "verify", "acquire", "verify", "edit", "verify", "finish"],
        "initial_reconstruction": {"source_model": str(model), "mesh_sha256": _digest(model),
                                    "sample_count": len(samples)},
        "decisions": {"acquire": first, "edit": edit, "finish": finish},
        "acquired_view_ids": evidence_ids,
        "validation": verification,
        "fit": {"planted_error_m": planted_m, "fitted_delta_m": delta_m,
                "training_before_m": initial_rmse, "training_after_m": after_rmse,
                "operator": "bounded_local_surface_offset", "radius_m": radius},
        "artifacts": {"before_edit": "before_edit.ply", "candidate_after_edit": "candidate_after_edit.ply"},
        "scope": "Zero-API saved Isaac RGB-D replay. The gate and edit are executable; robot motion, semantic operator discovery and whole-asset completeness remain outside this run.",
    }
    (out / "c2_episode.json").write_text(json.dumps(report, indent=2))
    (out / "decision_trace.jsonl").write_text("\n".join(json.dumps(x) for x in [
        {"stage": "initial_review", "evidence_ids": [0], "decision": first},
        {"stage": "post_acquisition_review", "evidence_ids": evidence_ids, "decision": edit},
        {"stage": "independent_verification", "evidence_ids": [3, 7], "decision": verification},
        {"stage": "final_review", "decision": finish},
    ]) + "\n")
    print(json.dumps(report, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
