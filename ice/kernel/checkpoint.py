"""
ice/kernel/checkpoint.py
────────────────────────
Checkpoint Manager for the ICE Cognitive Kernel.

Creates persistent snapshots at semantic boundaries:
  - task start
  - subgoal completion
  - before risky operations
  - after major verifications
  - periodic intervals (every 60s)

Recovery algorithm:
  restore checkpoint → observe live environment
  → compare assumptions vs live state
  → invalidate stale fields
  → reconstruct WorldState
  → resume from safest valid point

CRITICAL: Live environment always wins over stale checkpoint.
NEVER blindly resume a previous GUI position.
"""

from __future__ import annotations

import json
import os
import time
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any, Dict, List, Optional
from loguru import logger


_CHECKPOINT_DIR = Path(os.environ.get("ICE_CHECKPOINT_DIR", str(Path.home() / ".ice" / "checkpoints")))


@dataclass
class TaskCheckpoint:
    """A serializable checkpoint of task state at a semantic boundary."""
    checkpoint_id: str
    task_id: str
    prompt: str
    step: int
    timestamp: float
    state_version: int
    # What we believed to be true at this point
    active_window_title: str = ""
    active_app: str = ""
    current_url: str = ""
    completed_subgoals: List[str] = field(default_factory=list)
    goal_predicates: List[Dict[str, Any]] = field(default_factory=list)
    last_action_type: str = ""
    last_action_success: bool = False
    # Metadata
    boundary_reason: str = ""  # Why we checkpointed here
    

class CheckpointManager:
    """
    Creates, stores, and restores task checkpoints.
    
    Checkpoints are stored as JSON files in _CHECKPOINT_DIR.
    Only the last N=5 checkpoints per task are kept.
    """

    MAX_CHECKPOINTS_PER_TASK = 5
    PERIODIC_INTERVAL_S = 60.0

    def __init__(self) -> None:
        self._current_task_id: Optional[str] = None
        self._checkpoint_count: int = 0
        self._last_periodic_ts: float = 0.0
        _CHECKPOINT_DIR.mkdir(parents=True, exist_ok=True)

    def start_task(
        self,
        task_id: str,
        prompt: str,
        state_version: int,
    ) -> str:
        """Initialize checkpointing for a new task. Returns checkpoint_id."""
        self._current_task_id = task_id
        self._checkpoint_count = 0
        self._last_periodic_ts = time.time()
        return self.save(
            task_id=task_id,
            prompt=prompt,
            step=0,
            state_version=state_version,
            boundary_reason="task_start",
        )

    def save(
        self,
        task_id: str,
        prompt: str,
        step: int,
        state_version: int,
        active_window_title: str = "",
        active_app: str = "",
        current_url: str = "",
        completed_subgoals: Optional[List[str]] = None,
        last_action_type: str = "",
        last_action_success: bool = False,
        boundary_reason: str = "periodic",
    ) -> str:
        """Save a checkpoint. Returns checkpoint_id."""
        checkpoint_id = f"{task_id}_step{step}_{int(time.time())}"
        checkpoint = TaskCheckpoint(
            checkpoint_id=checkpoint_id,
            task_id=task_id,
            prompt=prompt,
            step=step,
            timestamp=time.time(),
            state_version=state_version,
            active_window_title=active_window_title,
            active_app=active_app,
            current_url=current_url,
            completed_subgoals=completed_subgoals or [],
            last_action_type=last_action_type,
            last_action_success=last_action_success,
            boundary_reason=boundary_reason,
        )

        filepath = _CHECKPOINT_DIR / f"{checkpoint_id}.json"
        try:
            with open(filepath, "w") as f:
                json.dump(asdict(checkpoint), f, indent=2)
            self._checkpoint_count += 1
            logger.debug(f"[Checkpoint] Saved: {checkpoint_id} ({boundary_reason})")
        except Exception as e:
            logger.warning(f"[Checkpoint] Save failed: {e}")

        # Prune old checkpoints for this task
        self._prune_old(task_id)
        return checkpoint_id

    def should_checkpoint_periodic(self) -> bool:
        """Return True if it's time for a periodic checkpoint."""
        return (time.time() - self._last_periodic_ts) >= self.PERIODIC_INTERVAL_S

    def update_periodic_time(self) -> None:
        self._last_periodic_ts = time.time()

    def get_latest(
        self,
        task_id: str,
    ) -> Optional[TaskCheckpoint]:
        """Get the most recent checkpoint for a task."""
        pattern = f"{task_id}_step"
        candidates = sorted(
            [f for f in _CHECKPOINT_DIR.glob(f"{task_id}_step*.json")],
            key=lambda f: f.stat().st_mtime,
            reverse=True,
        )
        if not candidates:
            return None
        try:
            with open(candidates[0]) as f:
                data = json.load(f)
            return TaskCheckpoint(**data)
        except Exception as e:
            logger.warning(f"[Checkpoint] Load failed: {e}")
            return None

    def validate_against_live(
        self,
        checkpoint: TaskCheckpoint,
        live_window_title: str,
        live_app: str = "",
        live_url: str = "",
    ) -> Dict[str, Any]:
        """
        Compare checkpoint assumptions against live environment.
        Returns dict of divergent fields and recommended action.
        
        CRITICAL: Live state always wins. Never blindly restore GUI position.
        """
        divergences = {}

        if checkpoint.active_window_title and live_window_title:
            if checkpoint.active_window_title.lower() not in live_window_title.lower():
                divergences["active_window"] = {
                    "expected": checkpoint.active_window_title,
                    "actual": live_window_title,
                    "severity": "HIGH",
                }

        if checkpoint.current_url and live_url:
            if checkpoint.current_url != live_url:
                divergences["current_url"] = {
                    "expected": checkpoint.current_url,
                    "actual": live_url,
                    "severity": "MEDIUM",
                }

        if divergences:
            logger.warning(f"[Checkpoint] Divergence detected: {list(divergences.keys())}")
        else:
            logger.debug("[Checkpoint] Live state matches checkpoint assumptions.")

        return {
            "divergences": divergences,
            "can_resume": len([d for d in divergences.values() if d.get("severity") == "HIGH"]) == 0,
            "action": "resume" if not divergences else "re_observe_then_resume",
        }

    def _prune_old(
        self,
        task_id: str,
    ) -> None:
        """Remove old checkpoints, keeping only the last N per task."""
        candidates = sorted(
            _CHECKPOINT_DIR.glob(f"{task_id}_step*.json"),
            key=lambda f: f.stat().st_mtime,
            reverse=True,
        )
        for old in candidates[self.MAX_CHECKPOINTS_PER_TASK:]:
            try:
                old.unlink()
            except Exception:
                pass


# Singleton
_checkpoint_manager: Optional[CheckpointManager] = None

def get_checkpoint_manager() -> CheckpointManager:
    global _checkpoint_manager
    if _checkpoint_manager is None:
        _checkpoint_manager = CheckpointManager()
    return _checkpoint_manager
