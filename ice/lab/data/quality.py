"""
ice/lab/data/quality.py
========================
Trajectory Quality Scorer.

Scores each trajectory on five normalised dimensions (0.0 – 1.0):

  correctness   Did the task succeed and was it verified?
  efficiency    How close to the minimal action count?
  reliability   Were all tool calls successful (no errors)?
  recovery      If a failure occurred, was it recovered from?
  latency       Latency relative to a per-task budget.

Composite:
  score = 0.40·C + 0.20·E + 0.20·R + 0.10·V + 0.10·L

Hard disqualification:
  - INVALID_TRIAL origin   → score = 0.0, disqualified
  - ENVIRONMENT_FAILURE    → score = 0.0, disqualified (not model's fault)
  - TOOL_FAILURE           → score = 0.0, disqualified (not model's fault)
  - 0 actions recorded     → score = 0.0
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Optional

from ice.lab.schema import TrajectoryTrace


@dataclass
class QualityResult:
    trajectory_id: str
    correctness: float
    efficiency: float
    reliability: float
    recovery: float
    latency: float
    composite: float
    disqualified: bool
    disqualification_reason: str = ""

    @property
    def is_gold(self) -> bool:
        return not self.disqualified and self.composite >= 0.85

    @property
    def tier(self) -> str:
        if self.disqualified:
            return "DISQUALIFIED"
        if self.composite >= 0.85:
            return "GOLD"
        if self.composite >= 0.60:
            return "ACCEPTABLE"
        return "LOW"


class TrajectoryQualityScorer:
    """
    Score a trajectory against configurable benchmarks.

    min_actions : expected minimal action count for the task (default 1).
    latency_budget_ms : maximum acceptable latency (default 5000 ms).
    """

    def __init__(
        self,
        min_actions: int = 1,
        latency_budget_ms: int = 5000,
    ) -> None:
        self.min_actions = max(1, min_actions)
        self.latency_budget_ms = latency_budget_ms

    def score(self, trace: TrajectoryTrace, trajectory_id: str = "") -> QualityResult:
        tid = trajectory_id or trace.trial_id

        # Hard disqualifiers
        if trace.failure is not None:
            origin = trace.failure.origin
            if origin in ("INVALID_TRIAL", "ENVIRONMENT_FAILURE", "TOOL_FAILURE"):
                return QualityResult(
                    trajectory_id=tid,
                    correctness=0.0, efficiency=0.0, reliability=0.0,
                    recovery=0.0, latency=0.0, composite=0.0,
                    disqualified=True,
                    disqualification_reason=f"Infrastructure failure: {origin}",
                )

        if not trace.actions:
            return QualityResult(
                trajectory_id=tid,
                correctness=0.0, efficiency=0.0, reliability=0.0,
                recovery=0.0, latency=0.0, composite=0.0,
                disqualified=True,
                disqualification_reason="No actions recorded",
            )

        # Correctness (0 or 1)
        correctness = 1.0 if (
            trace.result.get("success") and trace.result.get("verified")
        ) else 0.0

        # Efficiency: min_actions / actual_actions (clamped 0-1)
        actual = max(1, len(trace.actions))
        efficiency = min(1.0, self.min_actions / actual)

        # Reliability: fraction of tool calls that succeeded
        tool_calls = trace.tool_calls
        if tool_calls:
            ok = sum(1 for tc in tool_calls if tc.status == "SUCCESS")
            reliability = ok / len(tool_calls)
        else:
            reliability = 1.0  # No tool calls → no failures

        # Recovery: if the task succeeded despite a model failure, partial credit
        recovery = 0.0
        if trace.failure and trace.result.get("success"):
            recovery = 0.5   # Recovered
        elif not trace.failure and trace.result.get("success"):
            recovery = 1.0   # Clean success

        # Latency (clamped 0-1; higher is better)
        elapsed = trace.metrics.elapsed_ms or 0
        if elapsed <= 0:
            latency_score = 1.0
        else:
            latency_score = min(1.0, self.latency_budget_ms / elapsed)

        composite = (
            0.40 * correctness
            + 0.20 * efficiency
            + 0.20 * reliability
            + 0.10 * recovery
            + 0.10 * latency_score
        )

        return QualityResult(
            trajectory_id=tid,
            correctness=correctness,
            efficiency=efficiency,
            reliability=reliability,
            recovery=recovery,
            latency=latency_score,
            composite=round(composite, 4),
            disqualified=False,
        )
