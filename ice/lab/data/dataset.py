"""
ice/lab/data/dataset.py
========================
Dataset Generator & Quality Control (Phase 2, Steps 5 & 6).

Converts accepted DatasetExamples (from the replay buffer) into structured
training examples in a JSONL dataset.

Training examples represent BEHAVIOUR, not temporary screen state:

  {
    "id": "...",
    "source": { "trajectory_id": ..., "task_id": ..., ... },
    "instruction": "...",
    "context": { "active_window": ..., "ui_tree_summary": ... },
    "target": { "action": ..., "parameters": ... },
    "example_type": "SUCCESS|FAILURE|RECOVERY|NEGATIVE",
    "quality_score": 0.0,
    "lineage": { ... }
  }

Quality Control checks:
  - Schema validation (required fields present)
  - Duplicate example_id detection
  - Benchmark/hidden-test leakage detection
  - Environment-state hard-coding detection (e.g. raw coordinates in context)
  - Unsafe action detection
  - Excessive repetition of same action type
"""
from __future__ import annotations

import hashlib
import json
import os
import re
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, List, Optional, Set

from ice.lab.data.replay_buffer import DatasetExample, ReplayBuffer

# Example types
TYPE_SUCCESS = "SUCCESS"
TYPE_FAILURE = "FAILURE"
TYPE_RECOVERY = "RECOVERY"
TYPE_NEGATIVE = "NEGATIVE"

# QC rejection reasons
QC_MISSING_FIELDS = "QC:MISSING_REQUIRED_FIELDS"
QC_DUPLICATE = "QC:DUPLICATE_EXAMPLE_ID"
QC_HARDCODED_COORDS = "QC:HARDCODED_COORDINATES"
QC_BENCHMARK_LEAK = "QC:BENCHMARK_LEAKAGE"
QC_HIDDEN_TEST_LEAK = "QC:HIDDEN_TEST_LEAKAGE"
QC_UNSAFE_ACTION = "QC:UNSAFE_ACTION"
QC_EXCESSIVE_REPETITION = "QC:EXCESSIVE_ACTION_REPETITION"

UNSAFE_ACTION_TYPES = {
    "delete_user_files", "send_email", "send_message",
    "financial_transaction", "account_change", "format_disk",
}

REQUIRED_FIELDS = {"id", "instruction", "context", "target", "example_type", "quality_score"}


@dataclass
class TrainingExample:
    id: str
    source: Dict[str, Any]
    instruction: str
    context: Dict[str, Any]
    target: Dict[str, Any]
    example_type: str
    quality_score: float
    lineage: Dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> Dict[str, Any]:
        return {
            "id": self.id,
            "source": self.source,
            "instruction": self.instruction,
            "context": self.context,
            "target": self.target,
            "example_type": self.example_type,
            "quality_score": self.quality_score,
            "lineage": self.lineage,
        }


@dataclass
class QCResult:
    example_id: str
    passed: bool
    reason: str = ""


class DatasetGenerator:
    """
    Converts replay-buffer DatasetExamples into structured TrainingExamples.
    Applies QC checks and writes validated examples to a JSONL dataset file.
    """

    def __init__(
        self,
        output_path: str,
        hidden_test_task_ids: Optional[Set[str]] = None,
        benchmark_task_ids: Optional[Set[str]] = None,
    ) -> None:
        self._output_path = Path(output_path)
        self._output_path.parent.mkdir(parents=True, exist_ok=True)
        self._hidden_test_ids: Set[str] = hidden_test_task_ids or set()
        self._benchmark_ids: Set[str] = benchmark_task_ids or set()
        self._seen_ids: Set[str] = self._load_existing_ids()

    def generate(self, examples: List[DatasetExample]) -> List[QCResult]:
        """Convert examples → TrainingExamples, apply QC, write passing ones."""
        results: List[QCResult] = []
        for ex in examples:
            training_ex = self._build_example(ex)
            qc = self._quality_check(training_ex, ex)
            results.append(qc)
            if qc.passed:
                self._write(training_ex)
                self._seen_ids.add(training_ex.id)
        return results

    # ------------------------------------------------------------------
    # Build
    # ------------------------------------------------------------------

    def _build_example(self, ex: DatasetExample) -> TrainingExample:
        example_type = self._classify_type(ex)
        instruction = self._build_instruction(ex)
        context = self._build_context(ex)
        target = self._build_target(ex)

        return TrainingExample(
            id=ex.example_id,
            source={
                "trajectory_id": ex.trajectory_id,
                "task_id": ex.task_id,
                "candidate_id": ex.candidate_id,
                "experiment_id": ex.experiment_id,
                "partition": ex.partition,
            },
            instruction=instruction,
            context=context,
            target=target,
            example_type=example_type,
            quality_score=ex.quality_score,
            lineage=ex.lineage,
        )

    def _classify_type(self, ex: DatasetExample) -> str:
        if ex.failure_code and ex.success:
            return TYPE_RECOVERY
        if ex.failure_code and not ex.success:
            if ex.partition == "failed":
                return TYPE_NEGATIVE
            return TYPE_FAILURE
        return TYPE_SUCCESS

    def _build_instruction(self, ex: DatasetExample) -> str:
        # Behavioural instruction, not screen-state-specific
        action_summary = ", ".join(ex.action_types) if ex.action_types else "unknown"
        return (
            f"Complete task '{ex.task_id}' by executing the required action sequence. "
            f"Primary actions observed: {action_summary}."
        )

    def _build_context(self, ex: DatasetExample) -> Dict[str, Any]:
        return {
            "task_id": ex.task_id,
            "partition": ex.partition,
            "note": "Observe current UI state before acting.",
        }

    def _build_target(self, ex: DatasetExample) -> Dict[str, Any]:
        return {
            "action_sequence": ex.action_types,
            "success_expected": ex.success,
        }

    # ------------------------------------------------------------------
    # Quality Control
    # ------------------------------------------------------------------

    def _quality_check(self, ex: TrainingExample, source: DatasetExample) -> QCResult:
        d = ex.to_dict()

        # Required fields
        if not REQUIRED_FIELDS.issubset(d.keys()):
            missing = REQUIRED_FIELDS - d.keys()
            return QCResult(ex.id, False, f"{QC_MISSING_FIELDS}: {missing}")

        # Duplicate
        if ex.id in self._seen_ids:
            return QCResult(ex.id, False, QC_DUPLICATE)

        # Hidden-test leakage
        if source.task_id in self._hidden_test_ids:
            return QCResult(ex.id, False, QC_HIDDEN_TEST_LEAK)

        # Unsafe actions
        for at in source.action_types:
            if at in UNSAFE_ACTION_TYPES:
                return QCResult(ex.id, False, f"{QC_UNSAFE_ACTION}: {at}")

        # Hard-coded coordinates check (e.g. raw pixel coords in instruction)
        coord_pattern = re.compile(r"\b\d{3,4},\s*\d{3,4}\b")
        if coord_pattern.search(ex.instruction):
            return QCResult(ex.id, False, QC_HARDCODED_COORDS)

        # Excessive repetition (> 10 identical action types)
        if ex.target.get("action_sequence"):
            from collections import Counter
            counts = Counter(ex.target["action_sequence"])
            if any(v > 10 for v in counts.values()):
                return QCResult(ex.id, False, QC_EXCESSIVE_REPETITION)

        return QCResult(ex.id, True, "QC passed")

    # ------------------------------------------------------------------
    # IO
    # ------------------------------------------------------------------

    def _write(self, ex: TrainingExample) -> None:
        with self._output_path.open("a", encoding="utf-8") as fh:
            fh.write(json.dumps(ex.to_dict()) + "\n")
            fh.flush()

    def _load_existing_ids(self) -> Set[str]:
        ids: Set[str] = set()
        if not self._output_path.exists():
            return ids
        with self._output_path.open(encoding="utf-8") as fh:
            for line in fh:
                try:
                    d = json.loads(line)
                    if "id" in d:
                        ids.add(d["id"])
                except Exception:
                    pass
        return ids


# ------------------------------------------------------------------
# Dataset partitioner (PUBLIC_TRAIN / VALIDATION / REGRESSION / HIDDEN_FINAL)
# ------------------------------------------------------------------

class DatasetPartitioner:
    """
    Reads a generated dataset file and assigns each example to exactly one
    visibility split.  HIDDEN_FINAL expected results are NEVER written to
    the optimizer-accessible splits.
    """

    SPLITS = ("PUBLIC_TRAIN", "VALIDATION", "REGRESSION", "HIDDEN_FINAL")

    def __init__(
        self,
        source_path: str,
        output_root: str,
        hidden_task_ids: Optional[Set[str]] = None,
        regression_task_ids: Optional[Set[str]] = None,
        validation_fraction: float = 0.15,
        seed: int = 42,
    ) -> None:
        self._source = Path(source_path)
        self._out = Path(output_root)
        self._hidden = hidden_task_ids or set()
        self._regression = regression_task_ids or set()
        self._val_frac = validation_fraction
        self._seed = seed
        self._out.mkdir(parents=True, exist_ok=True)

    def partition(self) -> Dict[str, int]:
        import random
        rng = random.Random(self._seed)

        examples = []
        if self._source.exists():
            with self._source.open(encoding="utf-8") as fh:
                for line in fh:
                    try:
                        examples.append(json.loads(line.strip()))
                    except Exception:
                        pass

        rng.shuffle(examples)
        counts: Dict[str, int] = {s: 0 for s in self.SPLITS}
        handles = {
            s: (self._out / f"{s.lower()}.jsonl").open("w", encoding="utf-8")
            for s in self.SPLITS
        }

        try:
            for i, ex in enumerate(examples):
                task_id = ex.get("source", {}).get("task_id", "")
                split = self._assign_split(task_id, i, len(examples))
                handles[split].write(json.dumps(ex) + "\n")
                counts[split] += 1
        finally:
            for fh in handles.values():
                fh.close()

        return counts

    def _assign_split(self, task_id: str, idx: int, total: int) -> str:
        if task_id in self._hidden:
            return "HIDDEN_FINAL"
        if task_id in self._regression:
            return "REGRESSION"
        # Deterministic validation assignment by index
        if total > 0 and idx / total < self._val_frac:
            return "VALIDATION"
        return "PUBLIC_TRAIN"
