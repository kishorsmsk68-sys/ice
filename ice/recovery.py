"""
ice/recovery.py
───────────────
Recovery Waterfall System (Phase 8).

When an action fails verification, instead of retrying the same thing 3x,
the recovery system tries 9 progressively more aggressive strategies in order.

Strategy waterfall:
  1. retry_same           — Click/type again at same target
  2. scroll_reveal        — Scroll element into viewport
  3. keyboard_shortcut    — Try keyboard alternative (Ctrl+W instead of X button)
  4. dom_native_click     — Playwright DOM click (browser only)
  5. vision_redetect      — Re-run OmniParser and re-pick target element
  6. zoom_in_click        — Zoom viewport in, retry click
  7. alternative_workflow — Ask Planner for a different path to the same goal
  8. full_replan          — Discard entire plan, replan from current world state
  9. ask_user             — Cannot recover: ask human for help
"""

from __future__ import annotations

import time
from dataclasses import dataclass
from typing import Callable

from loguru import logger

import ice.act as act
from ice.config import cfg
from ice.world_model import WorldState

# ── Error Intelligence (Phase 10 upgrade) ─────────────────────────────────────
try:
    from ice.error_classifier import classify_error, ErrorClass, STRATEGY_HINTS
    from ice.kernel.failure_store import log_failure, search_failures, mark_resolved
    _ERROR_INTEL = True
except ImportError:
    _ERROR_INTEL = False


@dataclass
class RecoveryResult:
    """Outcome of a recovery attempt."""
    success: bool
    strategy_used: str
    gave_up: bool = False
    message: str = ""


def _is_whatsapp_task(world_state: WorldState | None, step_data: dict, command: str) -> bool:
    text = " ".join(
        (
            str(getattr(world_state, "current_goal", "")),
            str(step_data.get("action", "")),
            str(command),
        )
    ).lower()
    return "whatsapp" in text


class RecoveryWaterfall:
    """
    Ordered list of recovery strategies tried in sequence.
    Returns on the first strategy that succeeds.
    """

    def __init__(
        self,
        action_executor: Callable[[dict], bool] | None = None,
        verification_fn: Callable[[dict, dict], bool] | None = None,
        settle_time: float = 0.25,
        max_strategies: int | None = None,
        max_duration_s: float | None = None,
    ) -> None:
        self._action_executor = action_executor or act.execute
        self._verification_fn = verification_fn
        self._settle_time = settle_time
        self._max_strategies = max_strategies or cfg.production.recovery_max_strategies
        self._max_duration_s = max_duration_s or cfg.production.recovery_timeout_s

    def _guarded_execute(self, action: dict, step_data: dict, command: str) -> bool:
        """Run a recovery action through the same approval gate as normal execution."""
        from ice.safety import check_action_safety

        params = action.get("params", {})
        context = " | ".join(
            str(value)
            for value in (
                step_data.get("action", ""),
                action.get("action", ""),
            )
            if value
        )
        if not check_action_safety(action.get("action", ""), params, context):
            logger.warning("[Recovery] Safety gate blocked a recovery action.")
            return False
        if _is_whatsapp_task(None, step_data, command):
            act_name = action.get("action", "")
            if act_name in {
                "whatsapp_send_message",
                "whatsapp_send_media",
                "whatsapp_send_voice_note",
                "type",
            }:
                # A UI send can succeed before automation reports an error.
                # Replaying it during recovery is therefore a duplicate-send
                # risk. Leave reconciliation or an explicit user retry to the
                # WhatsApp pipeline instead.
                logger.warning(
                    "[Recovery] Refusing automatic WhatsApp resend; outcome may already be successful."
                )
                return False
        return bool(self._action_executor(action))

    def _perform_and_verify(self, action: dict, step_data: dict, command: str) -> bool:
        """Execute a candidate recovery action and prove its expected result."""
        if not self._guarded_execute(action, step_data, command):
            return False
        if not step_data.get("expect_ocr") and not step_data.get("expect_visual"):
            logger.warning("[Recovery] Refusing to claim recovery without an expected outcome.")
            return False

        time.sleep(self._settle_time)
        if self._verification_fn is not None:
            return bool(self._verification_fn(action, step_data))

        try:
            import ice.capture as capture
            import ice.verifier as verifier

            screenshot = capture.grab(label="recovery_verify")
            return bool(verifier.verify_action(screenshot, step_data, action))
        except Exception as exc:
            logger.warning(f"[Recovery] Post-recovery verification failed: {exc}")
            return False

    def recover(
        self,
        world_state: WorldState,
        failed_action: dict,            # {"action": ..., "params": ...}
        step_data: dict,                # {"action": ..., "expect_ocr": ..., "expect_visual": ...}
        command: str = "",
    ) -> RecoveryResult:
        """
        Attempt recovery from a failed action.

        Tries each strategy in order, returning on first success.
        """
        strategies = [
            ("vision_redetect",      self._vision_redetect),
            ("dom_native_click",     self._dom_native_click),
            ("scroll_reveal",        self._scroll_reveal),
            ("retry_same",           self._retry_same),
            ("keyboard_shortcut",    self._keyboard_shortcut),
            ("zoom_in_click",        self._zoom_in_click),
            ("alternative_workflow", self._alternative_workflow),
            ("full_replan",          self._full_replan),
            ("ask_user",             self._ask_user),
        ]

        action_name = failed_action.get("action", "")

        # == Phase 10: Error Intelligence ==
        _error_class = None
        if _ERROR_INTEL:
            try:
                _ocr = getattr(world_state, "last_ocr_text", "") if world_state else ""
                _error_class = classify_error(
                    screenshot=getattr(world_state, "screenshot", None),
                    exception=step_data.get("_exception"),
                    action=failed_action,
                    ocr_text=_ocr,
                    verifier_reason=step_data.get("_verifier_reason", ""),
                    error_msg=step_data.get("_error_msg", ""),
                )
                logger.info(f"[Recovery] Error classified -> {_error_class.value}")
                log_failure(
                    task_text=command,
                    action=failed_action,
                    error_class=_error_class.value,
                    error_msg=str(step_data.get("_error_msg", "")),
                    app_name=getattr(world_state, "active_app", ""),
                    screenshot=getattr(world_state, "screenshot", None),
                )
                _past_fixes = search_failures(command, app_name=getattr(world_state, "active_app", ""))
                if _past_fixes:
                    best = _past_fixes[0]
                    logger.info(f"[Recovery] Known fix: strategy={best['resolved_by']}")
                    _hints = [best["resolved_by"]] + STRATEGY_HINTS.get(_error_class, [])
                elif _error_class:
                    _hints = STRATEGY_HINTS.get(_error_class, [])
                else:
                    _hints = []
                if _hints:
                    strategies = sorted(
                        strategies,
                        key=lambda kv: _hints.index(kv[0]) if kv[0] in _hints else 999,
                    )
                    logger.info(f"[Recovery] Strategy order: {[s[0] for s in strategies[:4]]}")
            except Exception as _ei_exc:
                logger.warning(f"[Recovery] Error intelligence failed (non-fatal): {_ei_exc}")
        # == End Error Intelligence ==        logger.info(f"[Recovery] Starting waterfall for failed action: '{action_name}'")

        if getattr(world_state, "trap_type", "") in {"popup_ad", "browser_prompt"}:
            logger.info("[Recovery] Dismissing detected popup/browser dialog before continuing.")
            self._guarded_execute(
                {"action": "hotkey", "params": {"keys": ["esc"]}},
                step_data,
                command,
            )
            time.sleep(0.5)
            retry_res = self._retry_same(world_state, failed_action, step_data, command)
            if retry_res.success:
                return retry_res
            return RecoveryResult(
                success=True,
                strategy_used="dismiss_popup",
                message="Dismissed blocking dialog successfully.",
            )

        if getattr(world_state, "trap_type", "") in {"captcha", "confirmation_loop", "session_expired"}:
            return RecoveryResult(
                success=False,
                strategy_used="ask_user",
                message="Manual intervention is required for the detected protected dialog.",
                gave_up=True,
            )

        if action_name == "mcp_call":
            return RecoveryResult(
                success=False,
                strategy_used="mcp_service_failure",
                gave_up=True,
                message="MCP service calls are not retried through desktop click recovery.",
            )

        started = time.monotonic()
        for index, (name, fn) in enumerate(strategies):
            if index >= self._max_strategies:
                message = f"Recovery budget exhausted after {self._max_strategies} strategies."
                logger.warning(f"[Recovery] {message}")
                return RecoveryResult(
                    success=False,
                    strategy_used="budget_exhausted",
                    gave_up=True,
                    message=message,
                )
            if time.monotonic() - started >= self._max_duration_s:
                message = f"Recovery time limit exhausted after {self._max_duration_s:.1f}s."
                logger.warning(f"[Recovery] {message}")
                return RecoveryResult(
                    success=False,
                    strategy_used="timeout",
                    gave_up=True,
                    message=message,
                )
            logger.info(f"[Recovery] Trying strategy: {name}")
            try:
                result = fn(world_state, failed_action, step_data, command)
                if result.success:
                    if _ERROR_INTEL:
                        try:
                            mark_resolved(command, name, failed_action)
                        except Exception:
                            pass
                    logger.info(f"[Recovery] ✓ Recovered via: {name}")
                    return result
                else:
                    logger.debug(f"[Recovery] Strategy '{name}' did not succeed. Trying next.")
            except Exception as e:
                logger.warning(f"[Recovery] Strategy '{name}' raised: {e}")

        elapsed = time.monotonic() - started
        return RecoveryResult(
            success=False,
            strategy_used="all_failed",
            gave_up=True,
            message=f"All recovery strategies exhausted in {elapsed:.1f}s.",
        )

    # ── Strategies ────────────────────────────────────────────────────────────

    def _retry_same(self, world_state, failed_action, step_data, command) -> RecoveryResult:
        """Retry non-coordinate actions; stale clicks must be re-detected first."""
        if failed_action.get("action") in {"click", "double_click", "right_click"}:
            return RecoveryResult(
                success=False,
                strategy_used="retry_same",
                message="Stale coordinate clicks are not retried blindly.",
            )
        time.sleep(self._settle_time)
        ok = self._perform_and_verify(failed_action, step_data, command)
        return RecoveryResult(success=ok, strategy_used="retry_same")

    def _scroll_reveal(self, world_state, failed_action, step_data, command) -> RecoveryResult:
        """2. Scroll down to reveal potentially offscreen elements."""
        if _is_whatsapp_task(world_state, step_data, command):
            return RecoveryResult(
                success=False,
                strategy_used="scroll_reveal",
                message="Web WhatsApp recovery is self-managed.",
            )
        self._guarded_execute(
            {"action": "scroll", "params": {"direction": "down", "amount": 3}},
            step_data,
            command,
        )
        time.sleep(self._settle_time)
        if failed_action.get("action") in {"click", "double_click", "right_click"}:
            ok = self._vision_redetect(world_state, failed_action, step_data, command).success
        else:
            ok = self._perform_and_verify(failed_action, step_data, command)
        return RecoveryResult(success=ok, strategy_used="scroll_reveal")

    def _keyboard_shortcut(self, world_state, failed_action, step_data, command) -> RecoveryResult:
        """3. Try keyboard shortcut alternatives for common actions."""
        action = failed_action.get("action", "")
        goal = step_data.get("action", command).lower()

        # Map common goals to keyboard shortcuts
        shortcut_map = {
            "close": ["ctrl", "w"],
            "save": ["ctrl", "s"],
            "new tab": ["ctrl", "t"],
            "back": ["alt", "left"],
            "refresh": ["f5"],
            "open": ["ctrl", "o"],
            "find": ["ctrl", "f"],
            "select all": ["ctrl", "a"],
            "copy": ["ctrl", "c"],
            "paste": ["ctrl", "v"],
        }

        for keyword, keys in shortcut_map.items():
            if keyword in goal:
                logger.info(f"[Recovery] Trying hotkey: {'+'.join(keys)}")
                ok = self._perform_and_verify(
                    {"action": "hotkey", "params": {"keys": keys}},
                    step_data,
                    command,
                )
                return RecoveryResult(success=ok, strategy_used="keyboard_shortcut")

        return RecoveryResult(success=False, strategy_used="keyboard_shortcut",
                              message="No matching shortcut found.")

    def _dom_native_click(self, world_state, failed_action, step_data, command) -> RecoveryResult:
        """4. Try Playwright DOM click (browser only)."""
        if _is_whatsapp_task(world_state, step_data, command):
            return RecoveryResult(
                success=False,
                strategy_used="dom_native_click",
                message="WhatsApp is a native desktop app.",
            )
        active_app = world_state.active_app
        if active_app not in ("chrome", "msedge", "firefox", "brave", "edge"):
            return RecoveryResult(success=False, strategy_used="dom_native_click",
                                  message="Not in a browser.")
        try:
            import ice.browser as browser
            # Try click_by_text using the expected OCR text
            expect_text = step_data.get("expect_ocr", "")
            if expect_text:
                candidate = {
                    "action": "click_by_text",
                    "params": {"text": expect_text}
                }
                ok = self._perform_and_verify(candidate, step_data, command)
                return RecoveryResult(success=ok, strategy_used="dom_native_click")
        except Exception as e:
            logger.debug(f"[Recovery] DOM click failed: {e}")
        return RecoveryResult(success=False, strategy_used="dom_native_click")

    def _vision_redetect(self, world_state, failed_action, step_data, command) -> RecoveryResult:
        """5. Re-run OmniParser, find a fresh element match, retry click."""
        if _is_whatsapp_task(world_state, step_data, command):
            return RecoveryResult(success=False, strategy_used="vision_redetect", message="Handled internally")

        try:
            import ice.capture as capture
            from ice.omniparser import get_parser

            screenshot = capture.grab(label="recovery_redetect")
            parser = get_parser()
            _, elements = parser.parse(screenshot)
            world_state.update_from_omniparser(elements)

            # Search meaningful words, rather than only the last word (which is
            # often just "button" or "link").
            query = (step_data.get("expect_ocr") or step_data.get("action") or command).lower()
            stop_words = {"click", "the", "a", "an", "on", "button", "link", "open", "select"}
            terms = [word for word in query.split() if len(word) > 2 and word not in stop_words]
            matches = []
            for term in terms:
                matches.extend(world_state.get_elements_by_text(term))
            unique = {id(element): element for element in matches}
            matches = list(unique.values())

            if matches:
                best = max(matches, key=lambda e: e.confidence)
                cx, cy = best.center
                candidate = {"action": "click", "params": {"x": cx, "y": cy}}
                ok = self._perform_and_verify(candidate, step_data, command)
                return RecoveryResult(success=ok, strategy_used="vision_redetect")
        except Exception as e:
            logger.debug(f"[Recovery] Vision redetect failed: {e}")

        return RecoveryResult(success=False, strategy_used="vision_redetect")

    def _zoom_in_click(self, world_state, failed_action, step_data, command) -> RecoveryResult:
        """6. Zoom in (Ctrl++) to make elements larger, then retry click."""
        if _is_whatsapp_task(world_state, step_data, command):
            return RecoveryResult(
                success=False,
                strategy_used="zoom_in_click",
                message="Native WhatsApp recovery avoids coordinate zoom retries.",
            )
        # Zoom in twice
        zoom_action = {"action": "hotkey", "params": {"keys": ["ctrl", "plus"]}}
        self._guarded_execute(zoom_action, step_data, command)
        self._guarded_execute(zoom_action, step_data, command)
        time.sleep(self._settle_time)

        ok = self._perform_and_verify(failed_action, step_data, command)

        # Zoom back out
        self._guarded_execute(
            {"action": "hotkey", "params": {"keys": ["ctrl", "0"]}},
            step_data,
            command,
        )
        return RecoveryResult(success=ok, strategy_used="zoom_in_click")

    def _alternative_workflow(self, world_state, failed_action, step_data, command) -> RecoveryResult:
        """7. Ask the Planner for a completely different path to the same goal."""
        # This signals the orchestrator to replan this specific subgoal
        # by returning a special flag (success=False, strategy=alternative_workflow)
        # The orchestrator loop handles the actual replanning
        return RecoveryResult(
            success=False,
            strategy_used="alternative_workflow",
            message="REPLAN_SUBGOAL",  # Signal to orchestrator
        )

    def _full_replan(self, world_state, failed_action, step_data, command) -> RecoveryResult:
        """8. Discard the entire plan and replan from scratch."""
        return RecoveryResult(
            success=False,
            strategy_used="full_replan",
            message="REPLAN_FULL",  # Signal to orchestrator
        )

    def _ask_user(self, world_state, failed_action, step_data, command) -> RecoveryResult:
        """9. Cannot recover. Tell the user and wait."""
        from ice.speak import say
        goal = step_data.get("action", command)
        tried = "fresh screen checks, alternate controls, keyboard shortcuts, and replanning"
        say(f"I could not finish {goal}. I tried {tried}, but I still cannot prove it worked. Could you help me?" )
        return RecoveryResult(
            success=False,
            strategy_used="ask_user",
            gave_up=True,
            message=f"Could not complete: {goal}",
        )

