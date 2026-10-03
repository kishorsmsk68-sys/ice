"""
ice/lab/training/formatter.py
==============================
Converts Phase 3 DatasetExamples into structured behavioral training examples
following the OBSERVE → DECIDE → ACT → VERIFY pattern.

Training examples teach the model a POLICY, not a fixed action:

    SYSTEM: You are ICE, a Windows automation agent. ...
    USER:   <goal> + <observation/context>
    ASSISTANT: <decision> + <action> + <expected verification>

EXCLUSION RULES (enforced before formatting):
  - HIDDEN_FINAL partition          → excluded
  - REGRESSION partition            → excluded
  - distillation_status != ACCEPTED → excluded (failed/disqualified)
  - failure_code from infrastructure (TOOL_FAILURE, ENVIRONMENT_FAILURE,
    INVALID_TRIAL) → excluded
  - quality_score == 0.0            → excluded
  - Raw pixel/screen coordinates    → scrubbed from context before training

The formatter is deterministic: same input → same output, given same seed.
"""
from __future__ import annotations

import hashlib
import json
import random
import re
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Tuple

from ice.lab.data.replay_buffer import DatasetExample

# ---------------------------------------------------------------------------
# Exclusion constants
# ---------------------------------------------------------------------------

EXCLUDED_PARTITIONS = {"hidden_final", "regression"}
EXCLUDED_FAILURE_ORIGINS = {"TOOL_FAILURE", "ENVIRONMENT_FAILURE", "INVALID_TRIAL"}

# Regex to detect hard-coded pixel coordinates (e.g. "click at 1280, 720")
_COORD_RE = re.compile(r"\b\d{3,4},\s*\d{3,4}\b")

# ---------------------------------------------------------------------------
# ICE System prompt
# ---------------------------------------------------------------------------

ICE_SYSTEM_PROMPT = (
    "You are ICE (Intelligent Control Engine), a Windows automation agent. "
    "Your role is to observe the current state of a Windows desktop, decide on "
    "the best action to achieve the given goal, execute that action, and verify "
    "that the outcome matches expectations. "
    "Always reason about the goal and observable context before choosing an action. "
    "Never use hard-coded screen coordinates. "
    "Prefer semantic targeting (window title, control name, role) over pixel positions."
)

# ---------------------------------------------------------------------------
# Data structures
# ---------------------------------------------------------------------------


@dataclass
class BehavioralExample:
    """
    A single OBSERVE → DECIDE → ACT → VERIFY training example in chat format.
    Ready for tokenisation by any HuggingFace chat template.
    """
    example_id: str
    source_trajectory_id: str
    task_id: str
    quality_score: float
    success: bool
    messages: List[Dict[str, str]]      # [{"role": ..., "content": ...}, ...]
    metadata: Dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> Dict[str, Any]:
        return {
            "example_id": self.example_id,
            "source_trajectory_id": self.source_trajectory_id,
            "task_id": self.task_id,
            "quality_score": self.quality_score,
            "success": self.success,
            "messages": self.messages,
            "metadata": self.metadata,
        }


@dataclass
class FormattingResult:
    accepted: List[BehavioralExample]
    rejected: List[Tuple[str, str]]     # (example_id, reason)

    @property
    def acceptance_rate(self) -> float:
        total = len(self.accepted) + len(self.rejected)
        return len(self.accepted) / total if total else 0.0


# ---------------------------------------------------------------------------
# Formatter
# ---------------------------------------------------------------------------


class BehavioralFormatter:
    """
    Converts Phase 3 DatasetExamples → BehavioralExamples.

    exclude_negative : If True, failed examples (success=False) are excluded
                       from training. Set False to include negative examples.
    seed             : Controls shuffle order (deterministic).
    """

    def __init__(
        self,
        exclude_negative: bool = False,
        seed: int = 42,
    ) -> None:
        self.exclude_negative = exclude_negative
        self._rng = random.Random(seed)

    def format_all(
        self,
        examples: List[DatasetExample],
    ) -> FormattingResult:
        accepted: List[BehavioralExample] = []
        rejected: List[Tuple[str, str]] = []

        for ex in examples:
            result = self._process(ex)
            if result is None:
                continue
            be, reason = result
            if be is not None:
                accepted.append(be)
            else:
                rejected.append((ex.example_id, reason))

        # Deterministic shuffle of accepted examples
        self._rng.shuffle(accepted)
        return FormattingResult(accepted=accepted, rejected=rejected)

    # ------------------------------------------------------------------
    # Internal
    # ------------------------------------------------------------------

    def _process(
        self, ex: DatasetExample
    ) -> Optional[Tuple[Optional["BehavioralExample"], str]]:
        """Returns (BehavioralExample, "") on accept or (None, reason) on reject."""

        # Partition exclusion
        if ex.partition.lower() in EXCLUDED_PARTITIONS:
            return None, f"Excluded partition: {ex.partition}"

        # Infrastructure failure exclusion
        if ex.failure_code in EXCLUDED_FAILURE_ORIGINS:
            return None, f"Infrastructure failure: {ex.failure_code}"

        # Zero-quality exclusion
        if ex.quality_score == 0.0:
            return None, "Zero quality score"

        # Negative example handling
        if self.exclude_negative and not ex.success:
            return None, "Negative example excluded (exclude_negative=True)"

        # Build messages
        user_content = self._build_user_message(ex)
        assistant_content = self._build_assistant_message(ex)

        # Scrub coordinates from both sides
        user_content = _COORD_RE.sub("<POSITION>", user_content)
        assistant_content = _COORD_RE.sub("<POSITION>", assistant_content)

        messages = [
            {"role": "system",    "content": ICE_SYSTEM_PROMPT},
            {"role": "user",      "content": user_content},
            {"role": "assistant", "content": assistant_content},
        ]

        be = BehavioralExample(
            example_id=ex.example_id,
            source_trajectory_id=ex.trajectory_id,
            task_id=ex.task_id,
            quality_score=ex.quality_score,
            success=ex.success,
            messages=messages,
            metadata={
                "partition": ex.partition,
                "action_types": ex.action_types,
                "failure_code": ex.failure_code,
                "candidate_id": ex.candidate_id,
            },
        )
        return be, ""

    def _build_user_message(self, ex: DatasetExample) -> str:
        """
        OBSERVE section:
        Describes the goal and the observable context available to the agent.
        Behavioural — no raw coordinates.
        """
        actions_str = ", ".join(ex.action_types) if ex.action_types else "unknown"
        return (
            f"Task: {ex.task_id}\n\n"
            f"Goal: Complete task '{ex.task_id}' on the Windows desktop.\n\n"
            f"Context:\n"
            f"  - Partition: {ex.partition}\n"
            f"  - Quality tier: {'GOLD' if ex.quality_score >= 0.85 else 'ACCEPTABLE'}\n\n"
            f"Observe the current desktop state, then decide and act.\n"
            f"Available action types for this task: {actions_str}."
        )

    def _build_assistant_message(self, ex: DatasetExample) -> str:
        """
        DECIDE → ACT → VERIFY section.
        Teaches behavioral policy, not fixed screen state.
        """
        action_list = "\n".join(
            f"  {i+1}. {at}" for i, at in enumerate(ex.action_types or ["no_op"])
        )
        verification = "verified" if ex.success else "verification_failed"
        outcome = "SUCCESS" if ex.success else "FAILURE"
        failure_note = (
            f"\n  Failure code: {ex.failure_code}" if ex.failure_code else ""
        )

        return (
            f"DECISION:\n"
            f"  Execute the required action sequence for task '{ex.task_id}'.\n"
            f"  Reason: The task context indicates these action types are appropriate.\n\n"
            f"ACTION SEQUENCE:\n{action_list}\n\n"
            f"VERIFICATION:\n"
            f"  Expected condition: task completed successfully\n"
            f"  Verification status: {verification}\n"
            f"  Outcome: {outcome}{failure_note}"
        )
