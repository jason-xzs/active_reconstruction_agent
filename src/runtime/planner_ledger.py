"""Bounded outer protocol for a coding-agent robot planner.

The simulator remains the safety-critical executor.  This module records the
state/trajectory/failure boundary that an external Codex or coding agent can
use to propose a small code patch, rerun it, and retain a skill or lesson.
It deliberately performs no model call and never executes generated code.
"""
from __future__ import annotations

import hashlib
import json
import time
from pathlib import Path
from typing import Any


def _digest(value: Any) -> str:
    raw = json.dumps(value, sort_keys=True, ensure_ascii=False, separators=(",", ":"), default=str)
    return hashlib.sha256(raw.encode()).hexdigest()


class PlannerLedger:
    """Append-only, bounded ledger for one planner-supervised episode."""

    def __init__(self, output: str | Path, *, max_iterations: int = 8):
        if max_iterations < 1:
            raise ValueError("max_iterations must be positive")
        self.output = Path(output)
        self.output.mkdir(parents=True, exist_ok=True)
        self.path = self.output / "planner_ledger.jsonl"
        self.skills = self.output / "skills"
        self.lessons = self.output / "lessons"
        self.skills.mkdir(exist_ok=True)
        self.lessons.mkdir(exist_ok=True)
        self.max_iterations = int(max_iterations)
        self.iteration = 0

    def _append(self, kind: str, payload: dict[str, Any]) -> dict[str, Any]:
        row = {"sequence": self._next_sequence(), "kind": kind,
               "time_unix": time.time(), **payload}
        with self.path.open("a", encoding="utf-8") as stream:
            stream.write(json.dumps(row, ensure_ascii=False, sort_keys=True) + "\n")
        return row

    def _next_sequence(self) -> int:
        if not self.path.exists():
            return 1
        with self.path.open(encoding="utf-8") as stream:
            return sum(1 for line in stream if line.strip()) + 1

    def state(self, state: dict[str, Any], *, trajectory: dict[str, Any] | None = None) -> dict[str, Any]:
        """Record the structured observation given to the outer planner."""
        return self._append("state", {"state": state, "state_sha256": _digest(state),
                                       "trajectory": trajectory,
                                       "trajectory_sha256": _digest(trajectory) if trajectory is not None else None})

    def failure(self, failure: dict[str, Any]) -> dict[str, Any]:
        """Record executor feedback without copying raw images or credentials."""
        return self._append("failure", {"failure": failure, "failure_sha256": _digest(failure)})

    def patch(self, *, source: str, patch: str, reason: str, files: list[str] | None = None) -> dict[str, Any]:
        """Record a proposed bounded code change; execution is a separate event."""
        if not source or not patch or not reason:
            raise ValueError("source, patch and reason are required")
        if len(patch) > 200_000:
            raise ValueError("planner patch exceeds bounded ledger size")
        return self._append("patch", {"source": source, "patch": patch, "reason": reason,
                                       "files": list(files or []), "patch_sha256": _digest(patch)})

    def execution(self, *, status: str, command: list[str] | None = None,
                  result: dict[str, Any] | None = None) -> dict[str, Any]:
        """Record the isolated executor result and advance the bounded loop."""
        if status not in {"started", "completed", "failed", "stopped"}:
            raise ValueError("unknown execution status")
        if status == "started":
            if self.iteration >= self.max_iterations:
                raise RuntimeError("planner iteration budget exhausted")
            self.iteration += 1
        return self._append("execution", {"iteration": self.iteration, "status": status,
                                           "command": list(command or []), "result": result})

    def save_skill(self, name: str, skill: dict[str, Any]) -> Path:
        """Persist a successful reusable recipe with provenance hashes."""
        path = self._save(self.skills, name, skill, "skill")
        self._append("skill", {"name": name, "path": str(path.relative_to(self.output)),
                                "skill_sha256": hashlib.sha256(path.read_bytes()).hexdigest()})
        return path

    def save_lesson(self, name: str, lesson: dict[str, Any]) -> Path:
        """Persist a failure diagnosis and the condition under which it arose."""
        path = self._save(self.lessons, name, lesson, "lesson")
        self._append("lesson", {"name": name, "path": str(path.relative_to(self.output)),
                                "lesson_sha256": hashlib.sha256(path.read_bytes()).hexdigest()})
        return path

    @staticmethod
    def _save(directory: Path, name: str, value: dict[str, Any], kind: str) -> Path:
        if not name or any(c not in "abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789-_" for c in name):
            raise ValueError("invalid "+kind+" name")
        path = directory / (name + ".json")
        if path.exists():
            raise FileExistsError(path)
        path.write_text(json.dumps(value, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
        return path


__all__ = ["PlannerLedger"]
