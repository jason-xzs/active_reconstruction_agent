"""Verify reusable records, native bytes, calibration manifests and archived originals."""
from _bootstrap import ROOT
import argparse
import json
from datetime import datetime
from zoneinfo import ZoneInfo

from prepare_capture_dataset import digest
from reconstruction import load_observations
from runtime.result_paths import resolve_artifact


def validate(data):
    catalog = json.loads((data / "catalog.json").read_text())
    rows, native = [], []
    for collection in catalog["collections"]:
        folder = data / collection["path"]
        manifest_path = folder / "manifest.json"
        manifest = json.loads(manifest_path.read_text())
        if digest(manifest_path) != collection["manifest_sha256"]:
            raise ValueError("Manifest differs from catalog: " + collection["name"])
        records = load_observations(folder / "observations.jsonl")
        if len(records) != manifest["records"]:
            raise ValueError("Record count mismatch")
        for entry in manifest["files"]:
            path = folder / entry["file"]
            original = resolve_artifact(entry["original"])
            if digest(path) != entry["sha256"] or digest(original) != entry["sha256"]:
                raise ValueError("Native file or original changed: " + entry["file"])
            if digest(records[entry["record"]][entry["field"]]) != entry["sha256"]:
                raise ValueError("Observation resolves to different bytes")
            native.append(entry["bytes"])
        rows.append(dict(name=collection["name"], records=len(records),
                         manifest_sha256=digest(manifest_path)))
    blobs = list((data / "blobs").iterdir())
    return dict(updated_beijing=datetime.now(ZoneInfo("Asia/Shanghai")).isoformat(),
                collections=rows, total_records=sum(r["records"] for r in rows),
                logical_referenced_bytes=sum(native),
                unique_blob_bytes=sum(p.stat().st_size for p in blobs),
                unique_blob_files=len(blobs),
                hardlinked_blob_files=sum(p.stat().st_nlink > 1 for p in blobs),
                missing_files=[], original_hashes_all_verified=True,
                archived_originals_resolved=True, API_calls=0,
                deletion_policy="No distinct original capture removed; exact content shares storage. Thumbnails are disposable.")


if __name__ == "__main__":
    from pathlib import Path
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=ROOT / "data")
    args = parser.parse_args()
    report = validate(args.data.resolve())
    (args.data / "validation.json").write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n")
    print(json.dumps(report, ensure_ascii=False))
