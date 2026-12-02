"""Resolve a recorded continuation without moving or overwriting older predictions."""
import json
from pathlib import Path


def baseline_case(root,identity,method):
    root=Path(root);manifest=root/'baseline_overrides.json'
    overrides=json.loads(manifest.read_text()) if manifest.exists() else {}
    if identity+':'+method in overrides:return Path(overrides[identity+':'+method])
    candidate=root/'baseline_completion10'/identity
    return candidate if (candidate/(method+'_status.json')).exists() else root/'baseline_recovery10'/identity
