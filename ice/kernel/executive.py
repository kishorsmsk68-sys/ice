"""
ice/kernel/executive.py
───────────────────────
The Executive (Decision Authority) implementing the OODA+ Cognitive Loop.

Loop:
  OBSERVE → ORIENT → DECIDE → ACT → VERIFY → COMMIT → LEARN / RECOVER / REPLAN → CONTINUE

Key Properties:
  - Stateless: reads read-only snapshots from KernelStateManager
  - Re-evaluates on stale state version
  - Fast-path for bounded macros & shortcuts
  - Tiered verification before committing state
  - Independent goal satisfaction evaluation
  - LLM 'done' signal triggers independent evaluation (not auto-accept)
  - Max 50 steps per task (infinite loop prevention)
"""

from __future__ import annotations

import time
from typing import Any, Callable, Dict, Optional
from loguru import logger

from ice.kernel.models import (
    ActionLevel,
    BeliefStatus,
    GoalModel,
    GoalStatus,
    KernelAction,
    Observation,
    ObservationSource,
    StateSnapshot,
    VerificationResult,
    VerificationStatus,
)
from ice.kernel.recovery_manager import FailureClass, RecoveryManager
from ice.kernel.state_manager import KernelStateManager, get_kernel_state_manager
from ice.kernel.verifier import CompletionEvaluator, TieredVerifier
from ice.speak import say


class Executive:
    """The central decision authority for the ICE Cognitive Kernel."""

    MAX_STEPS = 50          # Hard cap on steps per task
    SPEAK_COOLDOWN_S = 2.0  # Prevent speak spam

    def __init__(
        self,
        state_manager: Optional[KernelStateManager] = None,
        verifier: Optional[TieredVerifier] = None,
        completion_evaluator: Optional[CompletionEvaluator] = None,
        recovery_manager: Optional[RecoveryManager] = None,
    ) -> None:
        self.sm = state_manager or get_kernel_state_manager()
        self.verifier = verifier or TieredVerifier()
        self.evaluator = completion_evaluator or CompletionEvaluator()
        self.recovery = recovery_manager or RecoveryManager()
        self._last_speak_time = 0.0

    # ── Master OODA+ Execution Entrypoint ────────────────────────────────────

    def execute_goal(
        self,
        prompt: str,
        observe_cb: Callable[[], Observation],
        execute_cb: Callable[[KernelAction, StateSnapshot], tuple[bool, Any]],
        reason_cb: Optional[Callable[[StateSnapshot, str], KernelAction]] = None,
        abort_event: Optional[Any] = None,
        stop_event: Optional[Any] = None,
        ui_emit_cb: Optional[Callable[[str, Any], None]] = None,
    ) -> bool:
        """
        Run the continuous OODA+ loop until the goal is verified complete, failed, or timed out.
        """
        # 1. Initialize Task in State Manager
        goal = self.sm.start_task(prompt)
        if not hasattr(goal, "start_time") or not goal.start_time:
            goal.start_time = time.monotonic()
            
        deadline = time.monotonic() + goal.timeout_s
        step = 0
        _done_signal_count = 0

        logger.info(f"[Executive] 🚀 Beginning OODA+ loop for goal: '{prompt}'")
        if ui_emit_cb:
            ui_emit_cb("thought", f"Starting: {prompt}")

        while True:
            step += 1
            # ── 0. Guard Rails ──────────────────────────────────────────────────
            if abort_event and abort_event.is_set():
                logger.warning("[Executive] Task aborted by user signal.")
                self.sm.fail_goal("Aborted by user")
                return False
            if stop_event and stop_event.is_set():
                logger.warning("[Executive] Task stopped by user signal.")
                self.sm.fail_goal("Stopped by user")
                return False

            if time.monotonic() > deadline:
                msg = f"Task exceeded timeout of {goal.timeout_s:.0f}s."
                logger.error(f"[Executive] {msg}")
                self.sm.fail_goal(msg)
                say(f"I've been working on this for too long. {msg}")
                return False

            if step > self.MAX_STEPS:
                msg = f"Task exceeded maximum step limit ({self.MAX_STEPS})."
                logger.error(f"[Executive] {msg}")
                self.sm.fail_goal(msg)
                say("I've taken too many steps. Stopping to avoid getting stuck.")
                return False

            # ── 1. OBSERVE ─────────────────────────────────────────────────
            try:
                obs = observe_cb()
                self.sm.ingest_observation(obs)
            except Exception as e:
                logger.error(f"[Executive] Observation capture failed: {e}")

            # ── 2. ORIENT ────────────────────────────────────────────────
            snapshot = self.sm.get_snapshot()

            # ── 3. DECIDE ────────────────────────────────────────────────
            # Check stall condition first
            if self.recovery.detect_stall(snapshot):
                recovery_type, recovery_params = self.recovery.plan_recovery(
                    FailureClass.STALL_DETECTED,
                    KernelAction(action_type="unknown"),
                    snapshot,
                )
                action = KernelAction(
                    action_type=recovery_type,
                    params=recovery_params,
                    thought="Stall recovery: breaking unproductive loop.",
                    bound_state_version=snapshot.version,
                )
            else:
                action = self._decide_next_action(snapshot, prompt, reason_cb)

            logger.info(f"[Executive] Step {step}: {action.action_type} | thought={action.thought[:80]}")

            # ── Handle special meta-actions ──────────────────────────────────
            
            if stop_event and stop_event.is_set():
                logger.warning("[Executive] Stop received before action commit.")
                self.sm.fail_goal("Stopped by user")
                return False

            if action.action_type == "speak":
                now = time.monotonic()
                if now - self._last_speak_time > self.SPEAK_COOLDOWN_S:
                    text_to_speak = action.params.get("text", action.thought)
                    say(text_to_speak)
                    self._last_speak_time = now

            # LLM returned "done" — verify independently before accepting
            if action.action_type in ("done", "satisfy_goal"):
                _done_signal_count += 1
                if _done_signal_count >= 1:
                    is_done, reason_msg = self.evaluator.evaluate(goal, snapshot)
                    if is_done:
                        self.sm.complete_goal(reason_msg)
                        done_msg = f"Done, sir — {prompt}"
                        say(done_msg)
                        if ui_emit_cb:
                            ui_emit_cb("done", True)
                        logger.success(f"[Executive] ✓ Verified Goal Completion: {reason_msg}")
                        return True
                    else:
                        logger.warning(f"[Executive] LLM claimed done, but evaluator rejected: {reason_msg}")
                        # Force re-observation instead of accepting fake completion
                        action = KernelAction(
                            action_type="re_observe",
                            thought=f"Completion rejected: {reason_msg}. Continuing.",
                            bound_state_version=snapshot.version,
                        )

            # re_observe: just loop back and observe again
            if action.action_type == "re_observe":
                logger.debug(f"[Executive] Re-observing: {action.thought}")
                time.sleep(0.5)
                continue

            if ui_emit_cb and action.thought:
                ui_emit_cb("thought", action.thought)

            # Check for stale decision
            if self.sm.is_action_stale(action):
                logger.warning(f"[Executive] Action '{action.action_type}' is stale (v{action.bound_state_version} vs current v{snapshot.version}). Re-orienting.")
                continue

            # ── 4. ACT ─────────────────────────────────────────────────────
            logger.info(f"[Executive] 🞡 Executing: {action.action_type} (v{action.bound_state_version})")
            try:
                exec_success, output = execute_cb(action, snapshot)
            except Exception as e:
                logger.error(f"[Executive] execute_cb raised: {e}")
                exec_success, output = False, None

            if stop_event and stop_event.is_set():
                logger.warning("[Executive] Stop received during action; refusing completion.")
                self.sm.fail_goal("Stopped by user")
                return False

            # If execute_cb returned a "completed" signal (from 'done' action handler)
            if isinstance(output, dict) and output.get("completed"):
                self.sm.complete_goal("Execution reported verified completion.")
                say(f"All done, sir.")
                if ui_emit_cb:
                    ui_emit_cb("done", True)
                return True

            # ── 5. VERIFY ────────────────────────────────────────────────
            # Re-fetch snapshot after execution (state may have changed)
            post_snapshot = self.sm.get_snapshot()
            verification = self.verifier.verify(action, post_snapshot, exec_success)
            logger.info(f"[Executive] Verification: {verification.status.value} — {verification.reason}")

            # ── 6. COMMIT STATE ──────────────────────────────────────────
            self.sm.commit_action(
                action,
                success=(verification.status == VerificationStatus.PASS),
                output=output,
            )

            # ── 7. RECOVER / REPLAN ────────────────────────────────────────
            if verification.status in (VerificationStatus.FAIL, VerificationStatus.CONFLICT):
                failure_class = self.recovery.classify_failure(action, verification, post_snapshot)
                rec_type, rec_params = self.recovery.plan_recovery(failure_class, action, post_snapshot)
                logger.warning(f"[Executive] Action failed ({failure_class.value}). Recovery: {rec_type}")
                # Brief pause before next OODA cycle
                time.sleep(0.3)

            # Loop continues naturally to next OBSERVE step

    # ── Decision Strategy ────────────────────────────────────────────────

    def _decide_next_action(
        self,
        snapshot: StateSnapshot,
        prompt: str,
        reason_cb: Optional[Callable[[StateSnapshot, str], KernelAction]],
    ) -> KernelAction:
        """
        Select the next best action using tiered decision-making:
        1. Fast-path specialist macros (WhatsApp, screenshot)
        2. LLM reasoning via reason_cb (the primary decision path)
        3. Fallback wait if no reason_cb available
        """
        # 1. Fast deterministic WhatsApp macro (only on first action)
        if snapshot.last_action_summary is None:
            try:
                from ice.app_skills import whatsapp
                wa_plan = whatsapp.get_plan(prompt)
                if wa_plan:
                    step0 = wa_plan[0]
                    if step0.get("skill_operation") == "screenshot":
                        return KernelAction(
                            level=ActionLevel.PRIMITIVE,
                            action_type="screenshot",
                            params=step0.get("skill_params", {}),
                            thought="Capturing screen for WhatsApp task.",
                            bound_state_version=snapshot.version,
                        )
                    return KernelAction(
                        level=ActionLevel.MACRO,
                        action_type=step0.get("skill_operation", "whatsapp_send"),
                        params=step0.get("skill_params", {}),
                        thought=f"Dispatching WhatsApp macro for: {prompt}",
                        bound_state_version=snapshot.version,
                    )
            except Exception:
                pass

            # Screenshot shortcut
            if "screenshot" in prompt.lower():
                return KernelAction(
                    level=ActionLevel.PRIMITIVE,
                    action_type="screenshot",
                    params={"path": r"C:\Users\HP\.ice\cache\current_screen.png"},
                    thought="Executing screenshot capture.",
                    bound_state_version=snapshot.version,
                )

        # 2. Primary Decision Path: LLM Reasoning
        if reason_cb:
            try:
                action = reason_cb(snapshot, prompt)
                if action and action.action_type:
                    return action
            except Exception as e:
                logger.error(f"[Executive] reason_cb failed: {e}")

        # 3. Fallback: wait and re-observe
        return KernelAction(
            action_type="wait",
            params={"seconds": 1.5},
            thought="Reasoning unavailable. Waiting before re-evaluation.",
            bound_state_version=snapshot.version,
        )
