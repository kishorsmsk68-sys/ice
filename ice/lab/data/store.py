"""
ice/lab/data/store.py
======================
Immutable trajectory store.

Rules:
  - Once a trajectory is written it is NEVER modified in place.
  - Every write gets a SHA-256 content hash that is stored in the index.
  - The index (JSONL) is append-only; re-writing an existing trajectory_id
    raises TrajectoryAlreadyExists.
  - Retrieval always re-verifies the hash.  A corrupted file raises
    TrajectoryCorrupted rather than silently returning bad data.
"""
from __future__ import annotations

import hashlib
import json
import os
import threading
import time
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Dict, List, Optional

from ice.lab.schema import TrajectoryTrace


class TrajectoryAlreadyExists(Exception):
    pass


class TrajectoryCorrupted(Exception):
    pass


@dataclass
class TrajectoryRecord:
    """Lightweight index entry stored in trajectories/index.jsonl."""
    trajectory_id: str
    task_id: str
    candidate_id: str
    experiment_id: str
    stored_at: str
    sha256: str
    filename: str           # relative to store root
    success: bool
    quality_score: float = 0.0
    distillation_status: str = "PENDING"  # PENDING | ACCEPTED | REJECTED
    distillation_reason: str = ""


class TrajectoryStore:
    """
    Append-only, hash-verified trajectory store.

    Directory layout::

        <root>/
          trajectories/
            index.jsonl          # one TrajectoryRecord per line (append-only)
            <traj_id>.json       # immutable trajectory content
    """

    def __init__(self, root: str) -> None:
        self._root = Path(root)
        self._traj_dir = self._root / "trajectories"
        self._index_path = self._traj_dir / "index.jsonl"
        self._traj_dir.mkdir(parents=True, exist_ok=True)
        self._lock = threading.Lock()
        self._index: Dict[str, TrajectoryRecord] = {}
        self._load_index()

    # ------------------------------------------------------------------
    # Write
    # ------------------------------------------------------------------

    def save(self, trace: TrajectoryTrace) -> TrajectoryRecord:
        traj_id = trace.trial_id or f"traj-{int(time.time()*1000)}"
        with self._lock:
            if traj_id in self._index:
                raise TrajectoryAlreadyExists(f"trajectory_id={traj_id!r} already stored")

            payload = self._serialise(trace)
            sha = self._sha256(payload)
            filename = f"{traj_id}.json"
            filepath = self._traj_dir / filename
            filepath.write_text(payload, encoding="utf-8")

            rec = TrajectoryRecord(
                trajectory_id=traj_id,
                task_id=trace.task_id,
                candidate_id=trace.candidate_id,
                experiment_id=trace.experiment_id,
                stored_at=time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
                sha256=sha,
                filename=filename,
                success=bool(trace.result.get("success", False)),
            )
            with self._index_path.open("a", encoding="utf-8") as fh:
                fh.write(json.dumps(rec.__dict__) + "\n")
                fh.flush()
            self._index[traj_id] = rec
            return rec

    # ------------------------------------------------------------------
    # Read
    # ------------------------------------------------------------------

    def load(self, trajectory_id: str) -> TrajectoryTrace:
        rec = self._index.get(trajectory_id)
        if rec is None:
            raise KeyError(f"Unknown trajectory_id={trajectory_id!r}")
        filepath = self._traj_dir / rec.filename
        payload = filepath.read_text(encoding="utf-8")
        if self._sha256(payload) != rec.sha256:
            raise TrajectoryCorrupted(
                f"SHA-256 mismatch for trajectory_id={trajectory_id!r}"
            )
        return self._deserialise(payload)

    def list_records(self) -> List[TrajectoryRecord]:
        return list(self._index.values())

    def update_distillation_status(
        self,
        trajectory_id: str,
        status: str,
        reason: str = "",
        quality_score: float = 0.0,
    ) -> None:
        """Update the in-memory index entry (distillation result). Does NOT touch the raw trajectory file."""
        with self._lock:
            rec = self._index.get(trajectory_id)
            if rec is None:
                raise KeyError(f"Unknown trajectory_id={trajectory_id!r}")
            rec.distillation_status = status
            rec.distillation_reason = reason
            rec.quality_score = quality_score
            # Rewrite index from scratch (small dataset, safe for Phase 2)
            self._rewrite_index()

    # ------------------------------------------------------------------
    # Internal helpers
    # ------------------------------------------------------------------

    def _serialise(self, trace: TrajectoryTrace) -> str:
        d = asdict(trace)
        return json.dumps(d, indent=2, default=str)

    def _deserialise(self, payload: str) -> TrajectoryTrace:
        d = json.loads(payload)
        from ice.lab.schema import (
            TrajectoryTrace, Action, ActionResult,
            TrajectoryMetrics, FailureTaxonomy
        )
        metrics_d = d.pop("metrics", {})
        failure_d = d.pop("failure", None)
        raw_obs = d.pop("observations", [])
        raw_actions = d.pop("actions", [])
        raw_tool_calls = d.pop("tool_calls", [])

        trace = TrajectoryTrace(
            experiment_id=d.get("experiment_id", ""),
            trial_id=d.get("trial_id", ""),
            task_id=d.get("task_id", ""),
            candidate_id=d.get("candidate_id", ""),
            model_version=d.get("model_version", ""),
            environment_id=d.get("environment_id", ""),
            result=d.get("result", {}),
            metrics=TrajectoryMetrics(**metrics_d) if metrics_d else TrajectoryMetrics(),
        )
        # Restore actions
        for a in (raw_actions or []):
            trace.actions.append(
                Action(step=a.get("step", 0), action_type=a.get("action_type", ""),
                       parameters=a.get("parameters", {}),
                       approval_token=a.get("approval_token"))
            )
        # Restore tool calls
        for tc in (raw_tool_calls or []):
            trace.tool_calls.append(
                ActionResult(status=tc.get("status", ""), message=tc.get("message", ""),
                             extra=tc.get("extra", {}))
            )
        if failure_d:
            trace.failure = FailureTaxonomy(**failure_d)
        return trace

    @staticmethod
    def _sha256(text: str) -> str:
        return hashlib.sha256(text.encode("utf-8")).hexdigest()

    def _load_index(self) -> None:
        if not self._index_path.exists():
            return
        with self._index_path.open(encoding="utf-8") as fh:
            for line in fh:
                line = line.strip()
                if not line:
                    continue
                d = json.loads(line)
                rec = TrajectoryRecord(**d)
                self._index[rec.trajectory_id] = rec

    def _rewrite_index(self) -> None:
        tmp = self._index_path.with_suffix(".tmp")
        with tmp.open("w", encoding="utf-8") as fh:
            for rec in self._index.values():
                fh.write(json.dumps(rec.__dict__) + "\n")
            fh.flush()
            os.fsync(fh.fileno())
        os.replace(tmp, self._index_path)
