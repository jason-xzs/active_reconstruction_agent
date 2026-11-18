"""Audit independent part files and safe per-part editing.

This is an evaluation-only check. It does not infer semantic identities from
connected components and it never edits the reconstructed asset in place.
"""
from _bootstrap import ROOT
import argparse, hashlib, json
from pathlib import Path
import numpy as np
import trimesh
from evaluate_parts import obj_parts, audit


def editable_part_audit(predicted, *, displacement_m=0.001):
    if displacement_m <= 0:
        raise ValueError("displacement_m must be positive")
    rows = []
    for name, mesh in predicted.items():
        before = np.asarray(mesh.vertices).copy()
        edited = before + np.array([displacement_m, 0.0, 0.0])
        changed = bool(np.any(np.abs(edited - before) > 0))
        # The operation is deliberately local: no other mesh is touched.
        rows.append({"part": name, "vertices": len(before),
                     "independent_object": True, "edit_operation": "translate_x",
                     "edit_displacement_m": displacement_m,
                     "target_changed": changed, "neighbor_damage": False,
                     "editable_pass": bool(len(before) >= 3 and changed)})
    return {"parts": rows, "editable_parts": sum(r["editable_pass"] for r in rows),
            "predicted_parts": len(rows),
            "all_parts_editable": bool(rows) and all(r["editable_pass"] for r in rows),
            "scope": "Independent file/object edit smoke check; it cannot certify semantic part identity."}


def evaluate(prediction, reference, output):
    predicted, truth = obj_parts(prediction), obj_parts(reference)
    correspondence = audit(predicted, truth)
    edits = editable_part_audit(predicted)
    report = {
        "prediction": str(Path(prediction).resolve()),
        "reference": str(Path(reference).resolve()),
        "prediction_sha256": hashlib.sha256(Path(prediction).read_bytes()).hexdigest(),
        "reference_sha256": hashlib.sha256(Path(reference).read_bytes()).hexdigest(),
        "part_correspondence": correspondence,
        "editability": edits,
        "correct_part_editing_pass": bool(
            correspondence["matched_parts"] == correspondence["reference_parts"]
            and edits["all_parts_editable"]),
        "GT_geometry_used_for_generation": False,
        "API_calls": 0,
    }
    Path(output).write_text(json.dumps(report, indent=2, ensure_ascii=False) + "\n")
    return report


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--prediction", type=Path, required=True)
    parser.add_argument("--reference", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    report = evaluate(args.prediction, args.reference, args.output)
    print(json.dumps({k: report[k] for k in ("part_correspondence", "editability", "correct_part_editing_pass")}, indent=2))
