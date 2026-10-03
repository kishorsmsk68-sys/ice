"""
ice/lab/export/integration.py
==============================
Phase 1 → Phase 2 → Phase 3 integration adapter.

Routes completed benchmark trajectories from the Phase 1 evaluation system
directly into the Phase 2 data pipeline (store → distil → replay buffer).

This is a thin wiring layer.  No logic from Phase 1 is duplicated.
No training happens here.

Typical call site (after BenchmarkRunner.run_task):

    adapter = EvaluationPipelineAdapter(store, distiller, replay_buffer)
    for trace in traces:
        adapter.ingest(trace)
"""
from __future__ import annotations

import time
from typing import Optional

from ice.lab.data.store import TrajectoryStore
from ice.lab.data.distiller import TrajectoryDistiller, ACCEPTED
from ice.lab.data.replay_buffer import ReplayBuffer, DatasetExample, make_example_id
from ice.lab.data.lineage import LineageTracker, LineageEntry
from ice.lab.schema import TrajectoryTrace


class EvaluationPipelineAdapter:
    """
    Ingests a Phase 1 TrajectoryTrace and routes it through:
      TrajectoryStore  → save (immutable)
      TrajectoryDistiller → distil (quality / duplicate check)
      ReplayBuffer     → route to correct partition
      LineageTracker   → record full provenance
    """

    def __init__(
        self,
        store: TrajectoryStore,
        distiller: TrajectoryDistiller,
        replay_buffer: ReplayBuffer,
        lineage_tracker: Optional[LineageTracker] = None,
    ) -> None:
        self._store = store
        self._distiller = distiller
        self._buf = replay_buffer
        self._lineage = lineage_tracker

    def ingest(self, trace: TrajectoryTrace) -> str:
        """
        Ingest one trajectory through the full pipeline.
        Returns the distillation decision ("ACCEPTED" | "REJECTED").
        """
        # 1. Save (immutable)
        rec = self._store.save(trace)

        # 2. Distil (quality / dedup / contradiction)
        decisions = self._distiller.distil([rec])
        decision = decisions[0] if decisions else None
        if decision is None:
            return "REJECTED"

        # 3. Route to replay partition
        if decision.decision == ACCEPTED:
            partition = self._pick_partition(trace, decision.tier)
            action_types = [a.action_type for a in trace.actions]
            example = DatasetExample(
                example_id=make_example_id(rec.trajectory_id, partition),
                trajectory_id=rec.trajectory_id,
                task_id=rec.task_id,
                candidate_id=rec.candidate_id,
                experiment_id=rec.experiment_id,
                partition=partition,
                stored_at=time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
                quality_score=decision.quality_score,
                success=rec.success,
                action_types=action_types,
                failure_code=trace.failure.code if trace.failure else None,
            )
            self._buf.add(example)

        # 4. Record lineage
        if self._lineage is not None:
            self._lineage.record(LineageEntry(
                entry_id=rec.trajectory_id,
                entry_type="TRAJECTORY",
                source_trajectory_id=rec.trajectory_id,
                task_id=rec.task_id,
                candidate_id=rec.candidate_id,
                model_version=trace.model_version,
                created_at=rec.stored_at,
                quality_score=decision.quality_score,
                acceptance_status=decision.decision,
                acceptance_reason=decision.reason,
            ))

        return decision.decision

    @staticmethod
    def _pick_partition(trace: TrajectoryTrace, tier: str) -> str:
        """Map quality tier and trace outcome to the correct replay partition."""
        if tier == "GOLD":
            return "gold"
        if trace.result.get("success"):
            if tier == "ACCEPTABLE":
                return "successful"
            return "edge_cases"
        if trace.failure and trace.result.get("success"):
            return "recovered"
        if not trace.result.get("success"):
            return "failed"
        return "successful"
