"""
ice/kernel/models.py
────────────────────
Immutable schemas and data structures for the ICE Cognitive Kernel.
"""

from __future__ import annotations

import time
import uuid
from dataclasses import dataclass, field
from enum import Enum
from typing import Any, Callable, Dict, List, Optional


class BeliefStatus(str, Enum):
    KNOWN = "KNOWN"
    LIKELY = "LIKELY"
    UNCERTAIN = "UNCERTAIN"
    STALE = "STALE"
    CONTRADICTED = "CONTRADICTED"
    UNKNOWN = "UNKNOWN"


class ObservationSource(str, Enum):
    UIA = "UIA"
    DOM = "DOM"
    FILESYSTEM = "FILESYSTEM"
    PROCESS = "PROCESS"
    VISION_OCR = "VISION_OCR"
    VISION_VLM = "VISION_VLM"
    TOOL_API = "TOOL_API"
    USER_INPUT = "USER_INPUT"
    SHORTCUT = "SHORTCUT"


class ActionLevel(str, Enum):
    STRATEGIC = "STRATEGIC"    # High-level objective management
    MACRO = "MACRO"            # Bounded local tactical controller
    PRIMITIVE = "PRIMITIVE"    # Deterministic single OS interaction (click, type, etc.)


class VerificationTier(int, Enum):
    TIER_0_IMPLICIT = 0        # Local typing/hotkey into focused field
    TIER_1_STRUCTURED = 1      # DOM / UIA / filesystem check (e.g. os.path.exists)
    TIER_2_MILESTONE = 2       # Subgoal/milestone completion check
    TIER_3_INDEPENDENT = 3     # Independent VLM/grounding verification for high-risk actions


class VerificationStatus(str, Enum):
    PASS = "PASS"
    FAIL = "FAIL"
    UNKNOWN = "UNKNOWN"
    CONFLICT = "CONFLICT"


class GoalStatus(str, Enum):
    PENDING = "PENDING"
    IN_PROGRESS = "IN_PROGRESS"
    SATISFIED = "SATISFIED"
    FAILED = "FAILED"
    CANCELLED = "CANCELLED"


@dataclass(frozen=True)
class GoalPredicate:
    """A declarative condition required to consider a goal or subgoal satisfied."""
    predicate_type: str        # e.g., "file_exists", "window_title_contains", "process_running", "ocr_contains", "api_true"
    target: str                # e.g., filepath, title regex, keyword
    expected_value: Any = True
    description: str = ""

    def evaluate(self, state: StateSnapshot) -> bool:
        # Evaluated deterministically where possible
        p_type = self.predicate_type.lower()
        if p_type == "file_exists":
            import os
            return os.path.exists(self.target)
        if p_type == "file_size_gt":
            import os
            try:
                return os.path.exists(self.target) and os.path.getsize(self.target) > int(self.expected_value)
            except Exception:
                return False
        if p_type == "window_title_contains":
            return self.target.lower() in state.active_window.get("title", "").lower()
        if p_type == "belief_true":
            b = state.beliefs.get(self.target)
            return b is not None and b.value == self.expected_value and b.status in (BeliefStatus.KNOWN, BeliefStatus.LIKELY)
        if p_type == "ocr_contains":
            ocr_text = state.beliefs.get("last_ocr_text")
            return ocr_text is not None and self.target.lower() in str(ocr_text.value).lower()
        return False


@dataclass
class GoalModel:
    id: str = field(default_factory=lambda: f"goal_{uuid.uuid4().hex[:8]}")
    raw_prompt: str = ""
    status: GoalStatus = GoalStatus.PENDING
    success_predicates: List[GoalPredicate] = field(default_factory=list)
    constraints: List[str] = field(default_factory=list)
    timeout_s: float = 120.0
    created_at: float = field(default_factory=time.time)
    completed_at: Optional[float] = None
    subgoals: List[str] = field(default_factory=list)
    current_subgoal_index: int = 0


@dataclass(frozen=True)
class Observation:
    observation_id: str = field(default_factory=lambda: f"obs_{uuid.uuid4().hex[:8]}")
    source: ObservationSource = ObservationSource.UIA
    timestamp: float = field(default_factory=time.time)
    state_version: int = 0
    confidence: float = 1.0
    freshness_ttl_s: float = 5.0
    structured_data: Dict[str, Any] = field(default_factory=dict)
    raw_reference: Optional[str] = None  # e.g., screenshot path or raw handle


@dataclass
class Belief:
    key: str
    value: Any
    status: BeliefStatus = BeliefStatus.KNOWN
    confidence: float = 1.0
    source: ObservationSource = ObservationSource.UIA
    timestamp: float = field(default_factory=time.time)
    expires_at: float = field(default_factory=lambda: time.time() + 10.0)
    evidence_ids: List[str] = field(default_factory=list)

    def is_stale(self, current_time: Optional[float] = None) -> bool:
        now = current_time or time.time()
        return now > self.expires_at


@dataclass
class StateSnapshot:
    """Read-only immutable snapshot delivered to the Executive."""
    version: int = 1
    timestamp: float = field(default_factory=time.time)
    task_id: str = "default_task"
    goal: Optional[GoalModel] = None
    active_window: Dict[str, Any] = field(default_factory=dict)
    beliefs: Dict[str, Belief] = field(default_factory=dict)
    recent_observations: List[Observation] = field(default_factory=list)
    detected_elements: List[Dict[str, Any]] = field(default_factory=list)
    last_action_summary: Optional[Dict[str, Any]] = None
    repeated_action_count: int = 0
    failure_streak: int = 0

    def get_belief(self, key: str, default: Any = None) -> Any:
        b = self.beliefs.get(key)
        if b and not b.is_stale(self.timestamp):
            return b.value
        return default


@dataclass
class KernelAction:
    action_id: str = field(default_factory=lambda: f"act_{uuid.uuid4().hex[:8]}")
    level: ActionLevel = ActionLevel.PRIMITIVE
    action_type: str = ""       # e.g. "click", "type", "hotkey", "macro_whatsapp_send", "satisfy_goal"
    params: Dict[str, Any] = field(default_factory=dict)
    thought: str = ""
    bound_state_version: int = 0
    confidence: float = 1.0
    risk_level: str = "LOW"     # LOW, MEDIUM, HIGH, IRREVERSIBLE
    created_at: float = field(default_factory=time.time)


@dataclass
class VerificationResult:
    status: VerificationStatus
    tier: VerificationTier
    confidence: float
    evidence_ids: List[str] = field(default_factory=list)
    reason: str = ""
    timestamp: float = field(default_factory=time.time)


@dataclass
class KernelEvent:
    event_id: str = field(default_factory=lambda: f"evt_{uuid.uuid4().hex[:8]}")
    event_type: str = ""        # e.g. "ObservationCreated", "ActionCommitted", "GoalCompleted"
    timestamp: float = field(default_factory=time.time)
    state_version: int = 0
    payload: Dict[str, Any] = field(default_factory=dict)
