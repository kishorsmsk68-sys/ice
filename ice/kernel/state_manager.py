"""
ice/kernel/state_manager.py
───────────────────────────
The SINGLE Authoritative Mutable State Owner for the ICE Cognitive Kernel.

Owns:
- State versioning (monotonic integer)
- Materialized beliefs derived from observations
- Append-only event history
- Immutable StateSnapshot generation for the Executive
- Stale action detection
"""

from __future__ import annotations

import threading
import time
from typing import Any, Dict, List, Optional
from loguru import logger

from ice.kernel.models import (
    Belief,
    BeliefStatus,
    GoalModel,
    GoalStatus,
    KernelAction,
    KernelEvent,
    Observation,
    ObservationSource,
    StateSnapshot,
    VerificationResult,
)


class KernelStateManager:
    """The authoritative state manager and event log."""

    _instance: Optional[KernelStateManager] = None
    _lock = threading.RLock()

    def __init__(self) -> None:
        self._version: int = 1
        self._task_id: str = "default_task"
        self._goal: Optional[GoalModel] = None
        self._active_window: Dict[str, Any] = {}
        self._beliefs: Dict[str, Belief] = {}
        self._observations: List[Observation] = []
        self._events: List[KernelEvent] = []
        self._detected_elements: List[Dict[str, Any]] = []
        self._last_action_summary: Optional[Dict[str, Any]] = None
        
        # Stall tracking metrics
        self._repeated_action_count: int = 0
        self._last_action_signature: str = ""
        self._failure_streak: int = 0
        self._last_progress_timestamp: float = time.time()

    @classmethod
    def get_instance(cls) -> KernelStateManager:
        with cls._lock:
            if cls._instance is None:
                cls._instance = KernelStateManager()
            return cls._instance

    # ── Task & Goal Lifecycle ──────────────────────────────────────────────────

    def start_task(self, prompt: str, timeout_s: float = 120.0) -> GoalModel:
        with self._lock:
            self._version += 1
            self._task_id = f"task_{int(time.time()*1000)}"
            self._goal = GoalModel(
                raw_prompt=prompt,
                status=GoalStatus.IN_PROGRESS,
                timeout_s=timeout_s,
            )
            # Reset session metrics
            self._repeated_action_count = 0
            self._last_action_signature = ""
            self._failure_streak = 0
            self._last_progress_timestamp = time.time()
            self._last_action_summary = None

            self._record_event("TaskStarted", {
                "task_id": self._task_id,
                "goal": prompt,
            })
            logger.info(f"[KernelStateManager] Task started (v{self._version}): {prompt}")
            return self._goal

    def set_goal_predicates(self, predicates: list) -> None:
        with self._lock:
            if self._goal:
                self._goal.success_predicates = predicates
                self._version += 1

    def complete_goal(self, reason: str = "Verified complete") -> None:
        with self._lock:
            self._version += 1
            if self._goal:
                self._goal.status = GoalStatus.SATISFIED
                self._goal.completed_at = time.time()
            self._record_event("GoalCompleted", {"reason": reason})
            logger.success(f"[KernelStateManager] Goal completed (v{self._version}): {reason}")

    def fail_goal(self, reason: str = "Execution failed") -> None:
        with self._lock:
            self._version += 1
            if self._goal:
                self._goal.status = GoalStatus.FAILED
            self._record_event("GoalFailed", {"reason": reason})
            logger.warning(f"[KernelStateManager] Goal failed (v{self._version}): {reason}")

    # ── Observation & Belief Materialization ───────────────────────────────────

    def ingest_observation(self, obs: Observation) -> int:
        """Ingest a new environmental observation and update beliefs atomically."""
        with self._lock:
            self._version += 1
            obs = Observation(
                observation_id=obs.observation_id,
                source=obs.source,
                timestamp=obs.timestamp,
                state_version=self._version,
                confidence=obs.confidence,
                freshness_ttl_s=obs.freshness_ttl_s,
                structured_data=obs.structured_data,
                raw_reference=obs.raw_reference,
            )
            self._observations.append(obs)
            if len(self._observations) > 50:
                self._observations.pop(0)

            # Materialize beliefs from structured observation
            now = time.time()
            ttl = obs.freshness_ttl_s

            if "active_window" in obs.structured_data:
                self._active_window = obs.structured_data["active_window"]
                self._beliefs["active_window"] = Belief(
                    key="active_window",
                    value=self._active_window,
                    status=BeliefStatus.KNOWN,
                    confidence=obs.confidence,
                    source=obs.source,
                    timestamp=now,
                    expires_at=now + ttl,
                    evidence_ids=[obs.observation_id],
                )

            if "elements" in obs.structured_data:
                self._detected_elements = obs.structured_data["elements"]

            if "ocr_text" in obs.structured_data:
                self._beliefs["last_ocr_text"] = Belief(
                    key="last_ocr_text",
                    value=obs.structured_data["ocr_text"],
                    status=BeliefStatus.KNOWN,
                    confidence=obs.confidence,
                    source=obs.source,
                    timestamp=now,
                    expires_at=now + ttl,
                    evidence_ids=[obs.observation_id],
                )

            # Any custom key/value beliefs
            for k, v in obs.structured_data.get("beliefs", {}).items():
                self._beliefs[k] = Belief(
                    key=k,
                    value=v,
                    status=BeliefStatus.KNOWN,
                    confidence=obs.confidence,
                    source=obs.source,
                    timestamp=now,
                    expires_at=now + ttl,
                    evidence_ids=[obs.observation_id],
                )

            self._record_event("ObservationIngested", {
                "source": obs.source.value,
                "obs_id": obs.observation_id,
            })
            return self._version

    def set_belief(self, key: str, value: Any, confidence: float = 1.0, ttl_s: float = 30.0, source: ObservationSource = ObservationSource.TOOL_API) -> None:
        with self._lock:
            self._version += 1
            now = time.time()
            self._beliefs[key] = Belief(
                key=key,
                value=value,
                status=BeliefStatus.KNOWN,
                confidence=confidence,
                source=source,
                timestamp=now,
                expires_at=now + ttl_s,
            )

    # ── Commit Action & Track Stall ───────────────────────────────────────────

    def commit_action(self, action: KernelAction, success: bool, output: Any = None) -> int:
        """Commit an executed action, updating stall metrics and state version."""
        with self._lock:
            self._version += 1
            sig = f"{action.action_type}:{repr(action.params)}"
            if sig == self._last_action_signature:
                self._repeated_action_count += 1
            else:
                self._repeated_action_count = 0
                self._last_action_signature = sig

            if success:
                self._failure_streak = 0
                self._last_progress_timestamp = time.time()
            else:
                self._failure_streak += 1

            self._last_action_summary = {
                "action_id": action.action_id,
                "action_type": action.action_type,
                "params": action.params,
                "success": success,
                "output": output,
                "timestamp": time.time(),
                "bound_version": action.bound_state_version,
                "committed_version": self._version,
            }

            self._record_event("ActionCommitted", self._last_action_summary)
            return self._version

    # ── State Verification & Staleness Checks ─────────────────────────────────

    def is_action_stale(self, action: KernelAction) -> bool:
        """Check if state has moved significantly past the version against which action was decided."""
        with self._lock:
            # If the state version has advanced by more than 2 revisions since decision,
            # or if the active window changed, flag as stale
            if action.bound_state_version == 0:
                return False
            divergence = self._version - action.bound_state_version
            return divergence > 3

    def get_snapshot(self) -> StateSnapshot:
        """Generate an immutable read-only snapshot for the Executive."""
        with self._lock:
            # Filter stale beliefs status
            now = time.time()
            evaluated_beliefs = {}
            for k, b in self._beliefs.items():
                if b.is_stale(now):
                    evaluated_beliefs[k] = Belief(
                        key=b.key,
                        value=b.value,
                        status=BeliefStatus.STALE,
                        confidence=b.confidence * 0.5,
                        source=b.source,
                        timestamp=b.timestamp,
                        expires_at=b.expires_at,
                        evidence_ids=b.evidence_ids,
                    )
                else:
                    evaluated_beliefs[k] = b

            # Safe active_window formatting
            active_win_dict = {}
            if isinstance(self._active_window, dict):
                active_win_dict = dict(self._active_window)
            elif hasattr(self._active_window, "__dict__"):
                active_win_dict = dict(self._active_window.__dict__)

            return StateSnapshot(
                version=self._version,
                timestamp=now,
                task_id=self._task_id,
                goal=self._goal,
                active_window=active_win_dict,
                beliefs=evaluated_beliefs,
                recent_observations=list(self._observations[-10:]),
                detected_elements=list(self._detected_elements),
                last_action_summary=dict(self._last_action_summary) if self._last_action_summary else None,
                repeated_action_count=self._repeated_action_count,
                failure_streak=self._failure_streak,
            )

    def _record_event(self, event_type: str, payload: Dict[str, Any]) -> None:
        evt = KernelEvent(
            event_type=event_type,
            timestamp=time.time(),
            state_version=self._version,
            payload=payload,
        )
        self._events.append(evt)
        if len(self._events) > 200:
            self._events.pop(0)


def get_kernel_state_manager() -> KernelStateManager:
    return KernelStateManager.get_instance()
