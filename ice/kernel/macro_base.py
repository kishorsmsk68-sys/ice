"""
ice/kernel/macro_base.py
────────────────────────
Base Controller for Bounded Tactical Macro Actions.

Macros are fast local controllers (Level B) that execute tactical sequences.
They MUST NOT become blind mini-DAGs:
- Bounded execution with timeouts
- Precondition validation
- State divergence detection (aborts immediately if window or state changes unexpectedly)
- Reports structured results with evidence
"""

from __future__ import annotations

import time
from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from typing import Any, Dict, Optional
from loguru import logger

from ice.kernel.models import StateSnapshot


@dataclass
class MacroResult:
    success: bool
    status: str = "COMPLETED"  # COMPLETED, FAIL_DIVERGENCE, FAIL_TIMEOUT, FAIL_PRECONDITION, FAIL_ERROR
    evidence: Dict[str, Any] = field(default_factory=dict)
    message: str = ""
    steps_executed: int = 0


class MacroActionController(ABC):
    """Abstract base class for all tactical Macro Actions."""

    name: str = "base_macro"
    timeout_s: float = 30.0

    @abstractmethod
    def check_preconditions(self, snapshot: StateSnapshot, params: Dict[str, Any]) -> tuple[bool, str]:
        """Check if environment is ready for this macro."""
        pass

    @abstractmethod
    def run(self, snapshot: StateSnapshot, params: Dict[str, Any], check_divergence_cb) -> MacroResult:
        """
        Execute the macro.
        check_divergence_cb is a callable () -> bool returning True if the environment has diverged
        and the macro MUST abort immediately.
        """
        pass

    def execute(self, snapshot: StateSnapshot, params: Dict[str, Any]) -> MacroResult:
        """Template method orchestrating bounded macro execution."""
        # 1. Precondition Check
        ok, reason = self.check_preconditions(snapshot, params)
        if not ok:
            logger.warning(f"[Macro:{self.name}] Precondition failed: {reason}")
            return MacroResult(
                success=False,
                status="FAIL_PRECONDITION",
                message=reason,
            )

        start_time = time.monotonic()
        expected_window = snapshot.active_window.get("title", "")

        def _is_diverged() -> bool:
            # Check timeout
            if time.monotonic() - start_time > self.timeout_s:
                logger.warning(f"[Macro:{self.name}] Timeout reached ({self.timeout_s}s).")
                return True
            # Check active window drift
            try:
                from ice.window_context import get_active_window
                curr = get_active_window()
                curr_title = getattr(curr, "title", "") if curr is not None else ""
                if expected_window and curr_title and expected_window.split()[0].lower() not in curr_title.lower():
                    # Window switched unexpectedly
                    logger.warning(f"[Macro:{self.name}] Active window diverged from '{expected_window}' to '{curr_title}'. Aborting.")
                    return True
            except Exception:
                pass
            return False

        logger.info(f"[Macro:{self.name}] Starting tactical macro execution.")
        try:
            res = self.run(snapshot, params, _is_diverged)
            logger.info(f"[Macro:{self.name}] Completed with status: {res.status}")
            return res
        except Exception as e:
            logger.exception(f"[Macro:{self.name}] Uncaught macro exception: {e}")
            return MacroResult(
                success=False,
                status="FAIL_ERROR",
                message=str(e),
            )
