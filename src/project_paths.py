"""Separate executed source location from shared installed dependencies."""
import os
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1]
WORKSPACE=Path(os.environ.get("RECONSTRUCTION_WORKSPACE",str(ROOT.parents[1])))
