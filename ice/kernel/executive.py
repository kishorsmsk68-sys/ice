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
from pathlib import Path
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
        recorder: Optional[Any] = None,
        approval_cb: Optional[Callable[[str, dict, str], bool]] = None,
    ) -> None:
        self.sm = state_manager or get_kernel_state_manager()
        self.verifier = verifier or TieredVerifier()
        self.evaluator = completion_evaluator or CompletionEvaluator()
        self.recovery = recovery_manager or RecoveryManager()
        self.recorder = recorder
        self.approval_cb = approval_cb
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
        approval_cb: Optional[Callable[[str, dict, str], bool]] = None,
    ) -> bool:
        """
        Run the continuous OODA+ loop until the goal is verified complete, failed, or timed out.
        """
        # 1. Initialize Task in State Manager
        from ice.config import cfg
        goal = self.sm.start_task(prompt, timeout_s=getattr(cfg.production, 'task_timeout_s', 300.0))
        if not hasattr(goal, "start_time") or not goal.start_time:
            goal.start_time = time.monotonic()
            
        deadline = time.monotonic() + goal.timeout_s
        step = 0
        _done_signal_count = 0

        logger.info(f"[Executive] 🚀 Beginning OODA+ loop for goal: '{prompt}'")
        if ui_emit_cb:
            ui_emit_cb("thought", f"Starting: {prompt}")

        task_id = str(getattr(goal, "id", int(time.time())))
        if hasattr(self, "recorder") and self.recorder:
            try:
                self.recorder.start_trace(task_id=task_id, prompt=prompt)
            except Exception as rec_err:
                logger.debug(f"[Executive] TrajectoryRecorder start_trace error: {rec_err}")

        while True:
            step += 1
            # ── 0. Guard Rails ──────────────────────────────────────────────────
            if abort_event and abort_event.is_set():
                logger.warning("[Executive] Task aborted by user signal.")
                self.sm.fail_goal("Aborted by user")
                if hasattr(self, "recorder") and self.recorder:
                    try:
                        self.recorder.finish_trace(success=False, verified=False, failure_code="ABORTED_BY_USER")
                    except Exception:
                        pass
                return False
            if stop_event and stop_event.is_set():
                logger.warning("[Executive] Task stopped by user signal.")
                self.sm.fail_goal("Stopped by user")
                if hasattr(self, "recorder") and self.recorder:
                    try:
                        self.recorder.finish_trace(success=False, verified=False, failure_code="STOPPED_BY_USER")
                    except Exception:
                        pass
                return False

            if time.monotonic() > deadline:
                msg = f"Task exceeded timeout of {goal.timeout_s:.0f}s."
                logger.error(f"[Executive] {msg}")
                self.sm.fail_goal(msg)
                say(f"I've been working on this for too long. {msg}")
                if hasattr(self, "recorder") and self.recorder:
                    try:
                        self.recorder.finish_trace(success=False, verified=False, failure_code="TIMEOUT")
                    except Exception:
                        pass
                return False

            if step > self.MAX_STEPS:
                msg = f"Task exceeded maximum step limit ({self.MAX_STEPS})."
                logger.error(f"[Executive] {msg}")
                self.sm.fail_goal(msg)
                say("I've taken too many steps. Stopping to avoid getting stuck.")
                if hasattr(self, "recorder") and self.recorder:
                    try:
                        self.recorder.finish_trace(success=False, verified=False, failure_code="MAX_STEPS_EXCEEDED")
                    except Exception:
                        pass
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
                        try:
                            from ice.kernel.failure_store import mark_resolved
                            mark_resolved(prompt, strategy_used="evaluator_verified")
                        except Exception:
                            pass
                        if hasattr(self, "recorder") and self.recorder:
                            try:
                                self.recorder.finish_trace(success=True, verified=True)
                            except Exception:
                                pass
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

            # ── 3.5. SAFETY GATE (Origin Tagging & Grounding Check) ────────
            from ice.kernel.safety import get_safety_gate
            safety_gate = get_safety_gate()
            screen_summary = str(snapshot.detected_elements[:5]) if snapshot.detected_elements else ""
            verdict = safety_gate.evaluate(action, transcript=prompt, screen_text=screen_summary)

            # Second-opinion consensus gate for stalled/flagged actions
            if verdict.allow:
                from ice.kernel.router import get_router
                router = get_router()
                stall_count = 1 if self.recovery.detect_stall(snapshot) else 0
                route_plan = router.plan_route(prompt, snapshot, stall_count=stall_count)
                if getattr(action, "needs_second_opinion", False) or route_plan.needs_second_opinion:
                    try:
                        second_ok = bool(router.get_second_opinion(prompt, action, screen_summary=screen_summary))
                    except Exception as sec_err:
                        logger.warning(f"[Executive] Second opinion check failed: {sec_err}. Requiring user confirmation.")
                        second_ok = False
                    if not second_ok:
                        from ice.kernel.models import SafetyVerdict
                        verdict = SafetyVerdict(
                            allow=False,
                            needs_confirm=True,
                            reason="Second-opinion safety review did not approve this action.",
                            risk=verdict.risk,
                            origin=verdict.origin,
                        )

            if not verdict.allow:
                if verdict.needs_confirm:
                    logger.warning(f"[Executive] ⚠️ Safety Gate requires confirmation: {verdict.reason}")
                    confirm_prompt = f"Shall I proceed with {action.action_type.replace('_', ' ')}?"
                    if action.params.get("contact"):
                        confirm_prompt = f"Shall I send this to {action.params['contact']}, sir?"
                    say(confirm_prompt)
                    if ui_emit_cb:
                        ui_emit_cb("approval", {
                            "action": action.action_type,
                            "params": action.params,
                            "reason": verdict.reason
                        })

                    # Resolve approval handler
                    handler = approval_cb or getattr(self, "approval_cb", None)
                    if handler is None:
                        try:
                            from ice.safety import _approval_handler
                            handler = _approval_handler
                        except Exception:
                            handler = None

                    approved = False
                    if handler is not None:
                        try:
                            approved = bool(handler(action.action_type, action.params or {}, verdict.reason))
                        except Exception as exc:
                            logger.error(f"[Executive] Approval handler raised exception: {exc}")
                            approved = False
                    else:
                        logger.error(f"[Executive] No approval handler configured; denying unconfirmed action: {action.action_type}")
                        approved = False

                    if not approved:
                        logger.warning(f"[Executive] Action '{action.action_type}' denied or timed out. Halting task.")
                        say("Action cancelled, sir.")
                        self.sm.fail_goal(f"Confirmation denied for {action.action_type}")
                        if hasattr(self, "recorder") and self.recorder:
                            try:
                                self.recorder.finish_trace(success=False, verified=False, failure_code="CONFIRMATION_DENIED")
                            except Exception:
                                pass
                        return False

                    setattr(action, "_user_approved", True)
                    logger.info(f"[Executive] Action '{action.action_type}' approved by user. Proceeding.")
                else:
                    logger.error(f"[Executive] 🛑 Safety Gate BLOCKED action: {verdict.reason}")
                    say(f"I cannot perform that action, sir: {verdict.reason}")
                    self.sm.fail_goal(verdict.reason)
                    if hasattr(self, "recorder") and self.recorder:
                        try:
                            self.recorder.finish_trace(success=False, verified=False, failure_code=verdict.reason)
                        except Exception:
                            pass
                    return False

            # ── 4. ACT ─────────────────────────────────────────────────────
            logger.info(f"[Executive] 🞡 Executing: {action.action_type} (v{action.bound_state_version} | Risk: {action.risk_tier.name})")
            try:
                exec_success, output = execute_cb(action, snapshot)
            except Exception as e:
                logger.error(f"[Executive] execute_cb raised: {e}")
                exec_success, output = False, None

            if stop_event and stop_event.is_set():
                logger.warning("[Executive] Stop received during action; refusing completion.")
                self.sm.fail_goal("Stopped by user")
                return False

            # If user explicitly cancelled/denied confirmation inside execute_cb, halt immediately
            if isinstance(output, dict) and output.get("cancelled"):
                logger.warning(f"[Executive] Action '{action.action_type}' cancelled by user. Halting without retry.")
                self.sm.fail_goal(f"Cancelled by user: {action.action_type}")
                return False

            # If execute_cb returned a "completed" signal (from 'done' action handler)
            if isinstance(output, dict) and output.get("completed"):
                if hasattr(self, "recorder") and self.recorder:
                    try:
                        from ice.lab.schema import ActionResult
                        action_result = ActionResult(success=True, output=output, error=None)
                        self.recorder.record_step(
                            step=step,
                            snapshot=snapshot,
                            action=action,
                            result=action_result,
                        )
                    except Exception as rec_err:
                        logger.debug(f"[Executive] TrajectoryRecorder record_step error: {rec_err}")

                self.sm.complete_goal("Execution reported verified completion.")
                say(f"All done, sir.")
                if ui_emit_cb:
                    ui_emit_cb("done", True)
                try:
                    from ice.kernel.failure_store import mark_resolved
                    mark_resolved(prompt, strategy_used="completed_successfully")
                except Exception:
                    pass
                if hasattr(self, "recorder") and self.recorder:
                    try:
                        self.recorder.finish_trace(success=True, verified=True)
                    except Exception:
                        pass
                return True

            # ── 5. VERIFY ────────────────────────────────────────────────
            # Re-observe after execution for non-trivial actions so verifier sees fresh state
            if action.action_type not in ("speak", "wait", "done", "satisfy_goal"):
                try:
                    post_obs = observe_cb()
                    self.sm.ingest_observation(post_obs)
                except Exception:
                    pass
            post_snapshot = self.sm.get_snapshot()
            try:
                verification = self.verifier.verify(action, post_snapshot, exec_success, execution_output=output)
            except TypeError:
                verification = self.verifier.verify(action, post_snapshot, exec_success)
            logger.info(f"[Executive] Verification: {verification.status.value} — {verification.reason}")

            # ── 5.5 TRAJECTORY RECORDING HOOK ───────────────────────────
            if hasattr(self, "recorder") and self.recorder:
                try:
                    from ice.lab.schema import ActionResult
                    action_result = ActionResult(
                        success=(verification.status == VerificationStatus.PASS),
                        output=output,
                        error=verification.reason if verification.status != VerificationStatus.PASS else None,
                    )
                    self.recorder.record_step(
                        step=step,
                        snapshot=snapshot,
                        action=action,
                        result=action_result,
                    )
                except Exception as rec_err:
                    logger.debug(f"[Executive] TrajectoryRecorder record_step error: {rec_err}")

            # ── 6. COMMIT STATE ──────────────────────────────────────────
            self.sm.commit_action(
                action,
                success=(verification.status == VerificationStatus.PASS),
                output=output,
            )

            # ── Auto-complete for single-step terminal actions ──────────────────
            # After open_app / open_url / new_tab PASSES verification the goal
            # is satisfied.  Without this guard the OODA loop re-calls the LLM
            # which issues another open_app -> infinite tab storm.
            _TERMINAL_ON_PASS = {
                "open_app", "open_url", "new_tab", "open_new_tab", "search_web",
                "batch",     # multi-URL batch completes the whole goal in one shot
                "mcp_call",  # Calendar / Gmail reads complete in one shot
                "set_volume",
                "run_blender_script",
                "run_blender_animation",
                "create_small_game",
                "build_game",
            }
            is_volume_hotkey = False
            if action.action_type == "hotkey":
                keys = action.params.get("keys", [])
                if isinstance(keys, str):
                    is_volume_hotkey = "volume" in keys.lower()
                elif isinstance(keys, (list, tuple)):
                    is_volume_hotkey = any("volume" in str(k).lower() for k in keys)

            _SINGLE_APP_TERMINAL = {"open_app", "open_url", "new_tab", "open_new_tab", "search_web"}
            _lower_prompt = (prompt or "").lower()
            _is_multi_target = any(
                sep in _lower_prompt for sep in (" and ", " then ", " also ", ", ", " & ")
            )
            _can_auto_complete = (
                action.action_type in _TERMINAL_ON_PASS or is_volume_hotkey
            ) and not (
                action.action_type in _SINGLE_APP_TERMINAL and _is_multi_target
            )

            if verification.status == VerificationStatus.PASS and _can_auto_complete:
                _complete_reason = verification.reason or f"'{action.action_type}' executed and verified."
                self.sm.complete_goal(_complete_reason)
                if ui_emit_cb:
                    ui_emit_cb("done", True)
                logger.success(
                    f"[Executive] Goal auto-completed after verified '{action.action_type}'."
                )
                if action.action_type not in ("mcp_call", "set_volume"):
                    say("Done, sir.")
                try:
                    from ice.kernel.failure_store import mark_resolved
                    mark_resolved(prompt, strategy_used="terminal_action_pass")
                except Exception:
                    pass
                if hasattr(self, "recorder") and self.recorder:
                    try:
                        self.recorder.finish_trace(success=True, verified=True)
                    except Exception:
                        pass
                return True

            # A confirmed WhatsApp send is itself the user's requested end
            # state.  Continuing the OODA loop invites the planner to issue
            # the same send a second time while it waits for UI evidence.
            # Do not apply this to read-only WhatsApp actions such as search
            # or opening a chat; those can legitimately need follow-up steps.
            if (
                verification.status == VerificationStatus.PASS
                and action.action_type in {
                    "whatsapp_send_message",
                    "whatsapp_send_media",
                    "whatsapp_send_voice_note",
                }
            ):
                self.sm.complete_goal("WhatsApp send accepted by the transport.")
                if ui_emit_cb:
                    ui_emit_cb("done", True)
                logger.success(
                    "[Executive] ✓ WhatsApp send completed; ending goal to prevent replay."
                )
                try:
                    from ice.kernel.failure_store import mark_resolved
                    mark_resolved(prompt, strategy_used="whatsapp_send")
                except Exception:
                    pass
                if hasattr(self, "recorder") and self.recorder:
                    try:
                        self.recorder.finish_trace(success=True, verified=True)
                    except Exception:
                        pass
                return True

            # ── 7. RECOVER / REPLAN / REFLEXION ────────────────────────────
            if verification.status in (VerificationStatus.FAIL, VerificationStatus.CONFLICT):
                # Log failure into failure_store (Reflexion verbal memory)
                try:
                    from ice.kernel.failure_store import log_failure
                    active_app = getattr(post_snapshot.active_window, "app_name", "") if post_snapshot.active_window else ""
                    log_failure(
                        task_text=prompt,
                        action={"action": action.action_type, "params": action.params},
                        error_class=verification.status.value,
                        error_msg=verification.reason or "Verification failed",
                        app_name=active_app,
                    )
                except Exception as fs_log_err:
                    logger.debug(f"[Executive] FailureStore log error: {fs_log_err}")

                # Asynchronously record failure lesson to SQLite memory
                try:
                    from ice.kernel.reflection import record_failure_lesson
                    record_failure_lesson(prompt, action.action_type, verification.reason)
                except Exception as exc:
                    logger.debug(f"[Executive] Reflexion hook error: {exc}")

                # Fast-fail on OAuth / auth errors so MCP doesn't loop 5x and hit cooldown
                if action.action_type == "mcp_call":
                    _out_low = str(output or "").lower()
                    if any(k in _out_low for k in ("invalid_grant", "token has been expired", "revoked", "unauthorized")):
                        auth_msg = "Google authentication expired. Please re-authorize Google Workspace and try again."
                        logger.error(f"[Executive] Auth error on mcp_call — aborting retries: {auth_msg}")
                        self.sm.fail_goal(auth_msg)
                        if ui_emit_cb:
                            ui_emit_cb("chat", auth_msg)
                            ui_emit_cb("done", True)
                        say(auth_msg)
                        return False

                # Fast-fail when Blender is not installed so executive doesn't loop 30x
                if action.action_type in ("run_blender_script", "run_blender_animation"):
                    _out_low = str(output or "").lower()
                    if "blender not found" in _out_low:
                        b_msg = "Blender is not installed on this PC, so I saved the script instead of running it."
                        logger.warning(f"[Executive] {b_msg}")
                        self.sm.fail_goal(b_msg)
                        if ui_emit_cb:
                            ui_emit_cb("chat", b_msg)
                            ui_emit_cb("done", True)
                        say(b_msg)
                        return False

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
                    params={"path": str(Path.home() / ".ice" / "cache" / "current_screen.png")},
                    thought="Executing screenshot capture.",
                    bound_state_version=snapshot.version,
                )

        # 2. Primary Decision Path: LLM Reasoning
        if reason_cb:
            try:
                # Check for stored Reflexion failure memory context
                try:
                    from ice.kernel.failure_store import get_failure_reflection_context
                    active_app = getattr(snapshot.active_window, "app_name", "") if snapshot.active_window else ""
                    ref_context = get_failure_reflection_context(prompt, active_app, limit=2)
                    if ref_context:
                        logger.info(f"[Executive] 💡 Injecting Reflexion memory into prompt:\n{ref_context}")
                        prompt = f"{prompt}\n{ref_context}"
                except Exception as ref_err:
                    logger.debug(f"[Executive] Reflexion context retrieval error: {ref_err}")

                # Check for stored Reflexion advisory lesson
                try:
                    from ice.kernel.reflection import get_relevant_lesson
                    lesson = get_relevant_lesson(prompt)
                    if lesson:
                        logger.info(f"[Executive] 💡 Injecting Reflexion lesson into prompt: {lesson}")
                        prompt = f"{prompt}\n[Advisory memory from past failure: {lesson}]"
                except Exception:
                    pass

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
