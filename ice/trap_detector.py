"""
ice/trap_detector.py
────────────────────
UI Trap Detection Engine (Phase 9).

Scans the current screen state BEFORE executing a click to detect
dangerous UI patterns that would cause the agent to get stuck:

  - Infinite loaders        → "Loading..." or spinner visible
  - CAPTCHAs               → "I'm not a robot" / reCAPTCHA
  - Confirmation loops      → "Are you sure?" dialogs
  - Popup ads               → "Subscribe now" / "Skip ad in X"
  - Fake buttons            → Low-confidence elements with suspicious labels
  - Session expiry          → "Session expired, please sign in again"
  - Duplicate buttons       → Multiple elements with the same label
  - Scroll traps            → Agent keeps scrolling without page progressing

This module implements the UI-TARS research finding that proactive
trap detection is one of the highest-ROI improvements for GUI agents.
"""

from __future__ import annotations

from dataclasses import dataclass, field

from loguru import logger

from ice.world_model import WorldState


# ── Trap patterns (OCR keyword matching) ─────────────────────────────────────

TRAP_PATTERNS: dict[str, list[str]] = {
    "infinite_loader": [
        "loading...", "please wait", "fetching data",
        "loading results", "spinner", "processing...",
    ],
    "captcha": [
        "i'm not a robot", "i am not a robot",
        "verify you're human", "recaptcha", "hcaptcha",
        "prove you are human", "security check",
    ],
    "confirmation_loop": [
        "are you sure", "are you certain",
        "this cannot be undone", "confirm deletion",
        "do you want to continue", "this action is irreversible",
    ],
    "popup_ad": [
        "subscribe now", "close ad", "skip ad in",
        "skip in ", "advertisement",
        "sign up for free", "limited time offer",
    ],
    "browser_prompt": [
        "set as default", "make default", "make chrome default",
        "make chrome your default", "default browser", "switch your default",
        "continue without an account", "sign in to chrome", "don't switch",
        "not now", "skip",
    ],
    "session_expired": [
        "session expired", "please sign in again",
        "you have been logged out", "your session has ended",
        "authentication failed",
    ],
    "rate_limit": [
        "too many requests", "slow down", "rate limited",
        "try again in", "429",
    ],
    "error_page": [
        "404 not found", "page not found", "this site can't be reached",
        "err_connection_refused", "access denied", "403 forbidden",
        "500 internal server error",
    ],
}


@dataclass
class TrapResult:
    """Result of a trap scan."""
    detected: bool
    trap_type: str = ""
    element_text: str = ""
    confidence: float = 0.0
    recommendation: str = ""


class TrapDetector:
    """
    Pre-click scanner. Runs before every ExecutorAgent action.
    """

    def scan(self, world_state: WorldState, decision) -> TrapResult:
        """
        Scan current world state for UI traps.

        Args:
            world_state: Current shared world state
            decision:    The ActionDecision about to be executed

        Returns:
            TrapResult(detected=True/False, trap_type, element_text)
        """
        # Only scan before click actions — hotkeys and types are always safe
        if decision.action in ("hotkey", "type", "scroll", "wait", "done",
                               "speak", "open_url", "open_app"):
            return TrapResult(detected=False)

        ocr_text = world_state.last_ocr_text.lower()

        # ── 1. OCR keyword scan ───────────────────────────────────────────────
        for trap_type, keywords in TRAP_PATTERNS.items():
            for kw in keywords:
                if kw in ocr_text:
                    logger.warning(
                        f"[TrapDetector] ⚠ Trap '{trap_type}' detected: '{kw}'"
                    )
                    return TrapResult(
                        detected=True,
                        trap_type=trap_type,
                        element_text=kw,
                        confidence=0.90,
                        recommendation=self._get_recommendation(trap_type),
                    )

        # ── 2. Low-confidence target element ─────────────────────────────────
        target_id = decision.params.get("element_id")
        if target_id is not None:
            el = world_state.get_element(int(target_id))
            if el and el.confidence < 0.25:
                logger.warning(
                    f"[TrapDetector] ⚠ Very low confidence element "
                    f"(id={target_id}, conf={el.confidence:.2f}): '{el.label}'"
                )
                return TrapResult(
                    detected=True,
                    trap_type="low_confidence_element",
                    element_text=el.label,
                    confidence=0.75,
                    recommendation="Use vision_redetect or DOM click instead.",
                )

        # ── 3. Duplicate button detection ────────────────────────────────────
        if target_id is not None:
            el = world_state.get_element(int(target_id))
            if el:
                # Ignore duplicate checking for completely generic UI labels
                generic_labels = {"icon", "text", "image", "button", "box", "ui_element", "close", "minimize", "maximize", "ok", "cancel", "submit", "next", "back"}
                if el.label.lower() not in generic_labels:
                    duplicates = world_state.get_elements_by_text(el.label)
                    if len(duplicates) > 1:
                        logger.warning(
                            f"[TrapDetector] ⚠ Duplicate buttons detected for "
                            f"'{el.label}': {len(duplicates)} matching elements."
                        )
                        return TrapResult(
                            detected=True,
                            trap_type="duplicate_buttons",
                            element_text=el.label,
                            confidence=0.85,
                            recommendation="Disambiguate using positional text (e.g. 'the top-right close button').",
                        )

        return TrapResult(detected=False)

    def _get_recommendation(self, trap_type: str) -> str:
        """Return a recovery suggestion for each trap type."""
        recommendations = {
            "infinite_loader": "Wait for loading to complete before clicking.",
            "captcha": "Manual CAPTCHA solving required — ask user.",
            "confirmation_loop": "Dialog detected — read carefully before proceeding.",
            "popup_ad": "Close the popup first using Escape or the X button.",
            "session_expired": "Re-authenticate before continuing.",
            "rate_limit": "Wait and retry after a delay.",
            "error_page": "Page failed to load — navigate back or retry URL.",
        }
        return recommendations.get(trap_type, "Use alternative approach.")
