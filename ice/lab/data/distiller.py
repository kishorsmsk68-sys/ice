"""
ice/lab/data/distiller.py
==========================
Trajectory Distiller (Phase 2, Step 3).

Rules:
  - Inputs are raw TrajectoryRecords from the TrajectoryStore.
  - Every decision (ACCEPTED / REJECTED) is recorded with an explicit reason.
  - Raw trajectory files are NEVER modified.
  - Only trajectories scoring >= gold_threshold are promoted to GOLD.
  - Failures are preserved in the FAILED partition for diagnostic use.
  - INVALID_TRIAL / ENVIRONMENT_FAILURE / TOOL_FAILURE go to DISQUALIFIED
    and are NOT used as model training data.
  - Duplicates (same task_id + action fingerprint) are flagged and rejected.
  - Contradictory examples (same input, opposite result) are flagged.
"""
from __future__ import annotations

import hashlib
import json
import logging
from dataclasses import dataclass
from typing import Dict, List, Optional, Tuple

from ice.lab.data.quality import TrajectoryQualityScorer, QualityResult
from ice.lab.data.store import TrajectoryStore, TrajectoryRecord

logger = logging.getLogger(__name__)

# Distillation decisions
ACCEPTED = "ACCEPTED"
REJECTED = "REJECTED"

# Rejection reason constants
REASON_DISQUALIFIED = "Infrastructure failure (TOOL/ENV/INVALID_TRIAL) — not model data"
REASON_LOW_QUALITY = "Composite quality score below threshold"
REASON_NO_ACTIONS = "No actions recorded"
REASON_DUPLICATE = "Duplicate: same task/action fingerprint already accepted"
REASON_CONTRADICTORY = "Contradictory: same input produced opposite results"
REASON_CORRUPTED = "Trajectory could not be loaded (corrupted or missing)"


@dataclass
class DistillationDecision:
    trajectory_id: str
    task_id: str
    decision: str           # ACCEPTED | REJECTED
    reason: str
    quality_score: float
    tier: str               # GOLD | ACCEPTABLE | LOW | DISQUALIFIED


class TrajectoryDistiller:
    """
    Analyses raw trajectories and decides which reach the replay partitions.

    gold_threshold    : minimum composite score for GOLD (default 0.85)
    accept_threshold  : minimum composite score to accept at all (default 0.60)
    scorer            : TrajectoryQualityScorer instance (or None → default)
    """

    def __init__(
        self,
        store: TrajectoryStore,
        gold_threshold: float = 0.85,
        accept_threshold: float = 0.60,
        scorer: Optional[TrajectoryQualityScorer] = None,
    ) -> None:
        self.store = store
        self.gold_threshold = gold_threshold
        self.accept_threshold = accept_threshold
        self.scorer = scorer or TrajectoryQualityScorer()

        # fingerprint → first accepted trajectory_id (for duplicate detection)
        self._seen_fingerprints: Dict[str, str] = {}
        # task_id → set of (action_fingerprint, result) for contradiction detection
        self._task_results: Dict[str, List[Tuple[str, bool]]] = {}

    def distil(self, records: Optional[List[TrajectoryRecord]] = None) -> List[DistillationDecision]:
        """
        Run distillation over all PENDING records in the store (or a subset).
        Updates the store index with ACCEPTED/REJECTED status.
        Returns a list of DistillationDecision for inspection/testing.
        """
        if records is None:
            records = [r for r in self.store.list_records() if r.distillation_status == "PENDING"]

        decisions: List[DistillationDecision] = []
        for rec in records:
            decision = self._evaluate(rec)
            decisions.append(decision)
            self.store.update_distillation_status(
                rec.trajectory_id,
                status=decision.decision,
                reason=decision.reason,
                quality_score=decision.quality_score,
            )
        return decisions

    # ------------------------------------------------------------------
    # Internal
    # ------------------------------------------------------------------

    def _evaluate(self, rec: TrajectoryRecord) -> DistillationDecision:
        # Load and verify
        try:
            trace = self.store.load(rec.trajectory_id)
        except Exception as exc:
            return DistillationDecision(
                trajectory_id=rec.trajectory_id,
                task_id=rec.task_id,
                decision=REJECTED,
                reason=f"{REASON_CORRUPTED}: {exc}",
                quality_score=0.0,
                tier="DISQUALIFIED",
            )

        # Score
        qr: QualityResult = self.scorer.score(trace, rec.trajectory_id)

        # Hard disqualification
        if qr.disqualified:
            return DistillationDecision(
                trajectory_id=rec.trajectory_id,
                task_id=rec.task_id,
                decision=REJECTED,
                reason=f"{REASON_DISQUALIFIED}: {qr.disqualification_reason}",
                quality_score=0.0,
                tier="DISQUALIFIED",
            )

        if not trace.actions:
            return DistillationDecision(
                trajectory_id=rec.trajectory_id,
                task_id=rec.task_id,
                decision=REJECTED,
                reason=REASON_NO_ACTIONS,
                quality_score=0.0,
                tier="DISQUALIFIED",
            )

        # Duplicate detection (same task_id + action type fingerprint)
        fingerprint = self._fingerprint(rec.task_id, trace)
        if fingerprint in self._seen_fingerprints:
            return DistillationDecision(
                trajectory_id=rec.trajectory_id,
                task_id=rec.task_id,
                decision=REJECTED,
                reason=f"{REASON_DUPLICATE} (original={self._seen_fingerprints[fingerprint]})",
                quality_score=qr.composite,
                tier=qr.tier,
            )

        # Contradiction detection
        success = bool(trace.result.get("success", False))
        prior_results = self._task_results.get(rec.task_id, [])
        for prior_fp, prior_success in prior_results:
            if prior_fp == fingerprint and prior_success != success:
                return DistillationDecision(
                    trajectory_id=rec.trajectory_id,
                    task_id=rec.task_id,
                    decision=REJECTED,
                    reason=REASON_CONTRADICTORY,
                    quality_score=qr.composite,
                    tier=qr.tier,
                )

        # Quality gate
        if qr.composite < self.accept_threshold:
            return DistillationDecision(
                trajectory_id=rec.trajectory_id,
                task_id=rec.task_id,
                decision=REJECTED,
                reason=f"{REASON_LOW_QUALITY}: score={qr.composite:.3f} < {self.accept_threshold}",
                quality_score=qr.composite,
                tier=qr.tier,
            )

        # Accept
        self._seen_fingerprints[fingerprint] = rec.trajectory_id
        self._task_results.setdefault(rec.task_id, []).append((fingerprint, success))

        return DistillationDecision(
            trajectory_id=rec.trajectory_id,
            task_id=rec.task_id,
            decision=ACCEPTED,
            reason="Quality and uniqueness checks passed",
            quality_score=qr.composite,
            tier=qr.tier,
        )

    @staticmethod
    def _fingerprint(task_id: str, trace) -> str:
        """Stable fingerprint from task_id + ordered action types."""
        action_sig = "|".join(a.action_type for a in trace.actions)
        raw = f"{task_id}::{action_sig}"
        return hashlib.md5(raw.encode()).hexdigest()
