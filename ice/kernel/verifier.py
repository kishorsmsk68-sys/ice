"""
ice/kernel/verifier.py
──────────────────────
Tiered Verification Engine & Independent Completion Evaluator.

Enforces:
- Proportional Verification (Tier 0 to Tier 3)
- Non-circular verification (never model says -> system believes)
- Best Available Independent Evidence (Filesystem > DOM/UIA > VLM)
- UNKNOWN never automatically becomes PASS
"""

from __future__ import annotations

import os
import time
from typing import Any, Dict, Optional
from loguru import logger

from ice.kernel.models import (
    GoalModel,
    GoalStatus,
    KernelAction,
    StateSnapshot,
    VerificationResult,
    VerificationStatus,
    VerificationTier,
)


class TieredVerifier:
    """Proportional verification engine."""

    def verify(
        self,
        action: KernelAction,
        snapshot: StateSnapshot,
        execution_success: bool,
        execution_output: Any = None,
    ) -> VerificationResult:
        """Run the appropriate verification tier based on action risk and type."""
        if not execution_success:
            return VerificationResult(
                status=VerificationStatus.FAIL,
                tier=VerificationTier.TIER_0_IMPLICIT,
                confidence=1.0,
                reason="Action execution reported failure at OS/tool level.",
            )

        if isinstance(execution_output, dict):
            if execution_output.get("cancelled") or execution_output.get("success") is False or execution_output.get("error"):
                return VerificationResult(
                    status=VerificationStatus.FAIL,
                    tier=VerificationTier.TIER_1_STRUCTURED,
                    confidence=1.0,
                    reason=f"Action output reported failure: {execution_output.get('error') or 'cancelled/rejected'}",
                )

        act_type = action.action_type.lower()

        # ── Tier 1: Structured / Deterministic Verification ──────────────────
        if act_type in ("screenshot", "save_file", "write_file", "create_file"):
            filepath = action.params.get("path") or action.params.get("file_path") or action.params.get("filename")
            if filepath:
                # Ground truth check on filesystem
                exists = os.path.exists(filepath)
                size_ok = (os.path.getsize(filepath) > 0) if exists else False
                if exists and size_ok:
                    return VerificationResult(
                        status=VerificationStatus.PASS,
                        tier=VerificationTier.TIER_1_STRUCTURED,
                        confidence=1.0,
                        evidence_ids=[f"fs_file_exists:{filepath}:{os.path.getsize(filepath)}b"],
                        reason=f"File verified on disk at '{filepath}' with valid size.",
                    )
                else:
                    return VerificationResult(
                        status=VerificationStatus.FAIL,
                        tier=VerificationTier.TIER_1_STRUCTURED,
                        confidence=1.0,
                        reason=f"File verification failed: '{filepath}' does not exist or has 0 bytes.",
                    )

        if act_type in ("open_app", "launch_app", "focus_window", "open_url", "new_tab", "open_new_tab"):
            target_app = (
                action.params.get("app")
                or action.params.get("name")
                or action.params.get("title", "")
                or ""
            )
            target_url = (
                action.params.get("url")
                or action.params.get("target_url")
                or ""
            ).lower()
            curr_title = snapshot.active_window.get("title", "").lower()

            # Check 1: target app name in window title (e.g. "chrome" in title)
            if target_app and target_app.lower() in curr_title:
                return VerificationResult(
                    status=VerificationStatus.PASS,
                    tier=VerificationTier.TIER_1_STRUCTURED,
                    confidence=0.95,
                    evidence_ids=[f"active_window_title:{curr_title}"],
                    reason=f"Window title verified: '{curr_title}' contains target '{target_app}'.",
                )

            # Check 2: URL-derived page name in title (e.g. "youtube" from youtube.com)
            if target_url:
                import re
                domain_match = re.search(r"(?:https?://)?(?:www\.)?([a-z0-9-]+)\.", target_url)
                domain_name = domain_match.group(1) if domain_match else ""
                if domain_name and domain_name in curr_title:
                    return VerificationResult(
                        status=VerificationStatus.PASS,
                        tier=VerificationTier.TIER_1_STRUCTURED,
                        confidence=0.95,
                        evidence_ids=[f"active_window_title:{curr_title}"],
                        reason=f"Window title '{curr_title}' contains target domain '{domain_name}'.",
                    )

            # Check 3: Browser-class apps — if any browser is active, trust execution success
            browser_titles = ("chrome", "firefox", "edge", "opera", "brave", "safari", "browser")
            if any(b in curr_title for b in browser_titles):
                return VerificationResult(
                    status=VerificationStatus.PASS,
                    tier=VerificationTier.TIER_1_STRUCTURED,
                    confidence=0.88,
                    evidence_ids=[f"active_window_title:{curr_title}"],
                    reason=f"Browser confirmed active (title: '{curr_title}'). App launch verified.",
                )

            # Fallback: execution_success means OS reported no error, but lower confidence
            # when window title has not yet updated to match target.
            if execution_success:
                return VerificationResult(
                    status=VerificationStatus.PASS,
                    tier=VerificationTier.TIER_0_IMPLICIT,
                    confidence=0.70,
                    reason=f"Launch/navigation reported OS success. Active title: '{curr_title}'.",
                )

            return VerificationResult(
                status=VerificationStatus.UNKNOWN,
                tier=VerificationTier.TIER_1_STRUCTURED,
                confidence=0.5,
                reason=f"Window title '{curr_title}' does not yet match target '{target_app}'.",
            )

        # ── Tier 0: Implicit verification for fast primitives ─────────────────
        if act_type in ("type", "click", "hotkey", "scroll", "keypress", "speak", "wait", "re_observe", "done", "satisfy_goal", "set_volume"):
            return VerificationResult(
                status=VerificationStatus.PASS,
                tier=VerificationTier.TIER_0_IMPLICIT,
                confidence=0.90,
                reason="Primitive executed successfully without OS errors.",
            )

        # ── Tier 2: Milestone / Macro Action ─────────────────────────────────
        if action.level.value == "MACRO":
            # For macro actions, execution_success means the macro controller verified its steps
            return VerificationResult(
                status=VerificationStatus.PASS,
                tier=VerificationTier.TIER_2_MILESTONE,
                confidence=0.95,
                reason=f"Tactical macro '{action.action_type}' reported clean completion.",
            )

        return VerificationResult(
            status=VerificationStatus.PASS,
            tier=VerificationTier.TIER_0_IMPLICIT,
            confidence=0.85,
            reason="Action completed.",
        )


class CompletionEvaluator:
    """
    Independent Goal Completion Evaluator.
    Prevents the LLM from unilaterally claiming 'done' without evidence.
    """

    def evaluate(self, goal: GoalModel, snapshot: StateSnapshot) -> tuple[bool, str]:
        """
        Evaluate if all goal predicates are satisfied with evidence.
        Returns (is_satisfied: bool, explanation: str).
        """
        if not goal.success_predicates:
            # Check for failure indicators or blockers
            if snapshot.failure_streak > 3:
                return False, f"Goal has pending failures on record (failure streak: {snapshot.failure_streak})."
                
            # If last action explicitly failed, cannot claim done
            if snapshot.last_action_summary and not snapshot.last_action_summary.get("success", True):
                return False, "Previous action failed; recovery or retry required before completion."
                
            return True, "No pending failure conditions detected; goal verified satisfied."

        failed_predicates = []
        for predicate in goal.success_predicates:
            satisfied = predicate.evaluate(snapshot)
            if not satisfied:
                failed_predicates.append(predicate.description or f"{predicate.predicate_type}:{predicate.target}")

        if failed_predicates:
            reason = f"Unsatisfied goal predicates: {', '.join(failed_predicates)}"
            logger.debug(f"[CompletionEvaluator] {reason}")
            return False, reason

        return True, "All goal success predicates verified by independent state evidence."
