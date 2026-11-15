"""Evidence-gated C2 action selection.

The language model may describe a defect, but it does not get to choose an
arbitrary action from prose.  This module turns the review into a small,
auditable contract:

* an edit needs repeated, consistent evidence and an operator that can express
  the defect;
* acquisition needs a reachable, overlapping candidate with positive expected
  information gain;
* otherwise the run stops with an explicit reason.

The numbers are decision thresholds, not a claim of calibrated probability or
an oracle for hidden geometry.  Callers should record the returned contract
before opening a new image or committing an edit.
"""
from __future__ import annotations

from copy import deepcopy
from typing import Any, Iterable


_DEFECT_KINDS = {"geometry", "appearance", "topology", "correspondence", "pose"}


def _finite_number(value: Any, default: float = 0.0) -> float:
    try:
        result = float(value)
    except (TypeError, ValueError):
        return default
    return result if result == result and abs(result) != float("inf") else default


def _defects(feedback: dict) -> list[dict]:
    """Normalize visible checks and explicit unresolved regions."""
    rows: list[dict] = []
    for row in feedback.get("defects", []) + feedback.get("defect_inventory", []):
        if isinstance(row, dict):
            rows.append(deepcopy(row))
    for row in feedback.get("visible_part_checks", []):
        if not isinstance(row, dict):
            continue
        if row.get("matches_visible_evidence") is False:
            rows.append({
                "region": row.get("part", "unnamed"),
                "kind": row.get("kind", "geometry"),
                "view_ids": row.get("view_ids", []),
                "evidence_consistency": row.get("evidence_consistency", 1.0),
                "operator_supported": row.get("operator_supported", False),
            })
    for row in feedback.get("appearance_checks", []):
        if isinstance(row, dict) and row.get("matches_visible_evidence") is False:
            rows.append({
                "region": row.get("part", row.get("region", "unnamed")),
                "kind": "appearance",
                "view_ids": row.get("view_ids", []),
                "evidence_consistency": row.get("evidence_consistency", 1.0),
                "operator_supported": row.get("operator_supported", False),
            })
    # Candidate-only defects are deliberately treated as uncertain.  They may
    # trigger an acquisition but cannot authorize a geometry edit on their own.
    for row in feedback.get("candidate_geometry_checks", []):
        if isinstance(row, dict) and row.get("requires_repair") is True:
            rows.append({
                "region": row.get("region", "candidate_only"),
                "kind": row.get("kind", "topology"),
                "view_ids": row.get("view_ids", []),
                "evidence_consistency": 0.0,
                "operator_supported": False,
                "candidate_only": True,
            })
    return rows


def diagnose_c2(feedback: dict | None, *, edit_candidates: Iterable[dict] = (),
                acquire_candidates: Iterable[dict] = (),
                edit_budget_remaining: int = 1) -> dict:
    """Return the frozen diagnostic used by :func:`choose_c2_action`.

    Candidate fields are intentionally plain JSON values so the diagnostic can
    be written to an experiment ledger without serializing model objects.
    """
    feedback = feedback or {}
    defects = _defects(feedback)
    normalized = []
    for defect in defects:
        kind = str(defect.get("kind", "geometry")).lower()
        if kind not in _DEFECT_KINDS:
            kind = "correspondence"
        views = defect.get("view_ids", [])
        views = sorted({int(v) for v in views if isinstance(v, int) and v >= 0})
        consistency = _finite_number(defect.get("evidence_consistency", 0.0))
        normalized.append({**defect, "kind": kind, "view_ids": views,
                          "evidence_consistency": max(0.0, min(1.0, consistency)),
                          "evidence_sufficient": len(views) >= 2 and consistency >= .75,
                          "operator_supported": bool(defect.get("operator_supported", False))})
    edit_rows = []
    for candidate in edit_candidates:
        if not isinstance(candidate, dict):
            continue
        gain = _finite_number(candidate.get("predicted_gain", candidate.get("expected_gain", 0.0)))
        cost = max(_finite_number(candidate.get("cost", candidate.get("cost_seconds", 1.0)), 1.0), 1e-9)
        edit_rows.append({**candidate, "predicted_gain": gain, "cost": cost,
                          "utility": gain / cost,
                          "feasible": bool(candidate.get("feasible", True)),
                          "operator_supported": bool(candidate.get("operator_supported", False))})
    acquire_rows = []
    for candidate in acquire_candidates:
        if not isinstance(candidate, dict):
            continue
        gain = _finite_number(candidate.get("expected_gain", candidate.get("predicted_new_surface_fraction", 0.0)))
        cost = max(_finite_number(candidate.get("cost", candidate.get("cost_seconds", 1.0)), 1.0), 1e-9)
        overlap = _finite_number(candidate.get("overlap", candidate.get("registration_overlap", 0.0)))
        acquire_rows.append({**candidate, "expected_gain": gain, "cost": cost,
                             "overlap": max(0.0, min(1.0, overlap)),
                             "utility": gain / cost,
                             "feasible": bool(candidate.get("feasible", False))})
    unsupported = [d for d in normalized if not d["operator_supported"]]
    uncertain = [d for d in normalized if not d["evidence_sufficient"]]
    diag = {
        "defects": normalized,
        "defect_count": len(normalized),
        "evidence_sufficient": bool(normalized) and not uncertain,
        "uncertain_regions": [d["region"] for d in uncertain],
        "unsupported_regions": [d["region"] for d in unsupported],
        "edit_candidates": edit_rows,
        "acquire_candidates": acquire_rows,
        "edit_budget_remaining": max(0, int(edit_budget_remaining)),
        "thresholds": {"min_evidence_views": 2, "min_consistency": .75,
                        "min_acquire_overlap": .20, "min_acquire_gain": 1e-3},
    }
    return diag


def choose_c2_action(feedback: dict | None, *, edit_candidates: Iterable[dict] = (),
                     acquire_candidates: Iterable[dict] = (), edit_budget_remaining: int = 1) -> dict:
    """Choose ``finish``, ``edit``, ``acquire`` or ``stop`` from a frozen gate."""
    diag = diagnose_c2(feedback, edit_candidates=edit_candidates,
                       acquire_candidates=acquire_candidates,
                       edit_budget_remaining=edit_budget_remaining)
    if not diag["defect_count"] and (feedback or {}).get("visible_geometry_acceptable") is True:
        return {"action": "finish", "reason": "No unresolved defect is recorded after the independent review.",
                "diagnostic": diag}

    eligible_edits = [c for c in diag["edit_candidates"]
                      if c["feasible"] and c["operator_supported"] and c["utility"] > 0]
    if (diag["evidence_sufficient"] and not diag["unsupported_regions"]
            and diag["edit_budget_remaining"] > 0 and eligible_edits):
        selected = max(eligible_edits, key=lambda row: row["utility"])
        return {"action": "edit", "selected": selected,
                "reason": "Repeated consistent evidence exists and the selected bounded operator covers the defect.",
                "diagnostic": diag}

    eligible_views = [c for c in diag["acquire_candidates"]
                      if c["feasible"] and c["overlap"] >= .20 and c["expected_gain"] >= 1e-3]
    if eligible_views:
        selected = max(eligible_views, key=lambda row: row["utility"])
        why = ("Evidence is insufficient or the edit operator cannot express the defect; acquire an overlapping view "
               "with positive expected gain before changing the asset.")
        return {"action": "acquire", "selected": selected, "reason": why, "diagnostic": diag}

    return {"action": "stop",
            "reason": "No evidence-supported edit and no reachable overlapping view with positive expected gain.",
            "diagnostic": diag}

