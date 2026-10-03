"""
ice/lab/data/replay_buffer.py
==============================
Partitioned, configurable replay buffer (Phase 2, Step 4).

Partitions::

    replay_buffer/
      gold/          — composite >= 0.85, clean success
      successful/    — accepted, success=True, below gold
      difficult/     — many actions or high failure rate on the task
      failed/        — model failures (diagnostic; not used as positive training data)
      recovered/     — failed initially but recovered to success
      regression/    — critical anchor examples (protected; cannot be removed)
      edge_cases/    — low frequency / high variance tasks

Rules:
  - regression/ examples are PROTECTED: they can never be deleted or overwritten.
  - Each partition stores lightweight DatasetExample records (not full trajectories).
  - Duplicate example IDs within a partition are rejected.
  - Sampling is deterministic given a seed and configurable per-partition ratios.
  - The buffer is backed by per-partition JSONL files.
"""
from __future__ import annotations

import hashlib
import json
import os
import random
import threading
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Dict, List, Optional


PARTITIONS = [
    "gold",
    "successful",
    "difficult",
    "failed",
    "recovered",
    "regression",
    "edge_cases",
]

PROTECTED_PARTITIONS = {"regression"}


@dataclass
class DatasetExample:
    """
    Lightweight record stored in each replay-buffer partition.
    Full trajectory can be retrieved from TrajectoryStore via trajectory_id.
    """
    example_id: str          # deterministic hash of source content
    trajectory_id: str
    task_id: str
    candidate_id: str
    experiment_id: str
    partition: str
    stored_at: str
    quality_score: float
    success: bool
    action_types: List[str]
    failure_code: Optional[str]
    lineage: Dict = field(default_factory=dict)

    def to_dict(self) -> dict:
        return asdict(self)

    @staticmethod
    def from_dict(d: dict) -> "DatasetExample":
        d = dict(d)
        d.setdefault("lineage", {})
        return DatasetExample(**d)


class ReplayBuffer:
    """
    Manages all replay partitions under a single root directory.
    Thread-safe append + protected-partition guard.
    """

    def __init__(self, root: str) -> None:
        self._root = Path(root)
        self._lock = threading.Lock()
        # in-memory partition caches
        self._data: Dict[str, Dict[str, DatasetExample]] = {p: {} for p in PARTITIONS}
        self._root.mkdir(parents=True, exist_ok=True)
        for p in PARTITIONS:
            (self._root / p).mkdir(exist_ok=True)
        self._load_all()

    # ------------------------------------------------------------------
    # Write
    # ------------------------------------------------------------------

    def add(self, example: DatasetExample) -> None:
        partition = example.partition
        if partition not in PARTITIONS:
            raise ValueError(f"Unknown partition: {partition!r}")

        with self._lock:
            part_data = self._data[partition]
            if example.example_id in part_data:
                return  # Silent dedup within partition

            part_data[example.example_id] = example
            self._append_to_file(partition, example)

    # ------------------------------------------------------------------
    # Delete (protected guard)
    # ------------------------------------------------------------------

    def remove(self, partition: str, example_id: str) -> None:
        if partition in PROTECTED_PARTITIONS:
            raise PermissionError(
                f"Partition {partition!r} is PROTECTED. "
                "Regression anchors cannot be removed."
            )
        with self._lock:
            self._data[partition].pop(example_id, None)
            self._rewrite_partition(partition)

    # ------------------------------------------------------------------
    # Sample
    # ------------------------------------------------------------------

    def sample(
        self,
        partition: str,
        n: int,
        seed: Optional[int] = None,
    ) -> List[DatasetExample]:
        """Return up to n examples from a partition, deterministically if seed is set."""
        examples = list(self._data[partition].values())
        rng = random.Random(seed)
        rng.shuffle(examples)
        return examples[:n]

    def sample_mixed(
        self,
        ratios: Dict[str, float],
        total: int,
        seed: Optional[int] = None,
    ) -> List[DatasetExample]:
        """
        Sample a mixed batch according to per-partition ratios.
        ratios example: {"gold": 0.5, "regression": 0.3, "failed": 0.2}
        """
        result: List[DatasetExample] = []
        for part, ratio in ratios.items():
            n = max(1, int(total * ratio))
            result.extend(self.sample(part, n, seed=seed))
        # Deduplicate by example_id
        seen = set()
        deduped = []
        for ex in result:
            if ex.example_id not in seen:
                seen.add(ex.example_id)
                deduped.append(ex)
        return deduped[:total]

    # ------------------------------------------------------------------
    # Query
    # ------------------------------------------------------------------

    def list_partition(self, partition: str) -> List[DatasetExample]:
        return list(self._data[partition].values())

    def count(self, partition: str) -> int:
        return len(self._data[partition])

    def stats(self) -> Dict[str, int]:
        return {p: len(self._data[p]) for p in PARTITIONS}

    # ------------------------------------------------------------------
    # Internal helpers
    # ------------------------------------------------------------------

    def _append_to_file(self, partition: str, example: DatasetExample) -> None:
        path = self._root / partition / "examples.jsonl"
        with path.open("a", encoding="utf-8") as fh:
            fh.write(json.dumps(example.to_dict()) + "\n")
            fh.flush()

    def _rewrite_partition(self, partition: str) -> None:
        path = self._root / partition / "examples.jsonl"
        tmp = path.with_suffix(".tmp")
        with tmp.open("w", encoding="utf-8") as fh:
            for ex in self._data[partition].values():
                fh.write(json.dumps(ex.to_dict()) + "\n")
            fh.flush()
            os.fsync(fh.fileno())
        os.replace(tmp, path)

    def _load_all(self) -> None:
        for partition in PARTITIONS:
            path = self._root / partition / "examples.jsonl"
            if not path.exists():
                continue
            with path.open(encoding="utf-8") as fh:
                for line in fh:
                    line = line.strip()
                    if not line:
                        continue
                    try:
                        ex = DatasetExample.from_dict(json.loads(line))
                        self._data[partition][ex.example_id] = ex
                    except Exception:
                        pass  # Skip corrupted lines; logged separately


def make_example_id(trajectory_id: str, partition: str) -> str:
    raw = f"{trajectory_id}::{partition}"
    return hashlib.md5(raw.encode()).hexdigest()
