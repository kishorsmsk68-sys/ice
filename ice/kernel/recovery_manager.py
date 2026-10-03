"""
ice/kernel/recovery_manager.py
──────────────────────────────
Failure Classification, Stall Detection, and Dynamic Recovery Manager.

Enforces:
- Explicit failure classification (not a one-size-fits-all retry)
- Stall detection (preventing infinite action loops)
- Evidence-grounded recovery (re-observing before acting)
"""

from __future__ import annotations

import time
from enum import Enum
from typing import Any, Dict, Optional, Tuple
from loguru import logger

from ice.kernel.models import (
    BeliefStatus,
    KernelAction,
    StateSnapshot,
    VerificationResult,
    VerificationStatus,
)


class FailureClass(str, Enum):
    ACTION_FAILURE = "ACTION_FAILURE"        # Primitive failed at OS level
    TOOL_FAILURE = "TOOL_FAILURE"            # Subsystem or driver crashed
    STATE_DIVERGENCE = "STATE_DIVERGENCE"    # Reality changed unexpectedly (window closed/popup)
    TIMEOUT = "TIMEOUT"                      # Operation exceeded deadline
    STALL_DETECTED = "STALL_DETECTED"        # Repeated actions without progress
    UNKNOWN_STATE = "UNKNOWN_STATE"          # Verification returned UNKNOWN or CONFLICT
    GOAL_BLOCKED = "GOAL_BLOCKED"            # Unrecoverable error requiring user input
    PERMISSION_DENIED = "PERMISSION_DENIED"  # Missing rights
    ELEMENT_NOT_FOUND = "ELEMENT_NOT_FOUND"  # Target UI element missing
    APPLICATION_CRASHED = "APPLICATION_CRASHED" # App unexpectedly died
    NETWORK_FAILURE = "NETWORK_FAILURE"      # Network connectivity issues


class RecoveryManager:
    """Classifies failures and selects adaptive recovery strategies."""

    MAX_REPEATED_ACTIONS = 3
    MAX_FAILURE_STREAK = 3

    def __init__(self):
        self._stall_recovery_escalation = 0

    def detect_stall(self, snapshot: StateSnapshot) -> bool:
        """Check if the agent is stuck in an infinite or unproductive loop."""
        if snapshot.repeated_action_count >= self.MAX_REPEATED_ACTIONS:
            logger.warning(f"[RecoveryManager] Stall detected: repeated action count = {snapshot.repeated_action_count}")
            return True
        if snapshot.failure_streak >= self.MAX_FAILURE_STREAK:
            logger.warning(f"[RecoveryManager] Stall detected: failure streak = {snapshot.failure_streak}")
            return True
        return False

    def classify_failure(
        self,
        action: KernelAction,
        verification: VerificationResult,
        snapshot: StateSnapshot,
    ) -> FailureClass:
        """Classify why an action failed to select the right recovery strategy."""
        if self.detect_stall(snapshot):
            return FailureClass.STALL_DETECTED

        if verification.status == VerificationStatus.UNKNOWN:
            return FailureClass.UNKNOWN_STATE
            
        if verification.reason and "not found" in verification.reason.lower():
            return FailureClass.ELEMENT_NOT_FOUND

        # Check for window divergence
        active_title = snapshot.active_window.get("title", "")
        if not active_title:
            return FailureClass.STATE_DIVERGENCE

        return FailureClass.ACTION_FAILURE

    def plan_recovery(
        self,
        failure_class: FailureClass,
        action: KernelAction,
        snapshot: StateSnapshot,
    ) -> Tuple[str, Dict[str, Any]]:
        """
        Produce a dynamic recovery action based on the exact failure class.
        Returns (recovery_action_type, params).
        """
        logger.info(f"[RecoveryManager] Planning recovery for {failure_class.value} after '{action.action_type}'")

        if failure_class == FailureClass.STALL_DETECTED:
            self._stall_recovery_escalation += 1
            if snapshot.repeated_action_count > 5 or self._stall_recovery_escalation > 2:
                return "speak", {"text": "I seem to be stuck. Could you help me?", "thought": "Stuck in a loop. Asking user for help."}
            # Stall: break focus, dismiss popups with Escape, and re-orient
            return "hotkey", {"keys": ["escape"], "thought": "Stall detected. Dismissing blocking overlays with Escape."}

        if failure_class == FailureClass.ELEMENT_NOT_FOUND:
            return "scroll", {"direction": "down", "thought": "Element not found. Scrolling down to reveal it."}

        if failure_class == FailureClass.APPLICATION_CRASHED:
            app_name = action.params.get("app") or action.params.get("name") or "unknown"
            return "launch_app", {"app": app_name, "thought": f"Application crashed. Attempting to reopen {app_name}."}

        if failure_class == FailureClass.STATE_DIVERGENCE:
            # Re-focus target or re-observe
            return "re_observe", {"thought": "Environment diverged. Refreshing full visual and accessibility state."}

        if failure_class == FailureClass.UNKNOWN_STATE:
            # Wait briefly and re-inspect
            return "wait", {"duration": 1.0, "thought": "State uncertain. Waiting for UI animation to settle."}

        # Default action failure recovery: fallback to shortcut or re-orientation
        return "re_observe", {"thought": "Action failed. Re-evaluating screen context."}
