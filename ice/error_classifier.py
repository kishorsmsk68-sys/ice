"""
ice/error_classifier.py
========================
Error Intelligence — classifies WHY an action failed.

Instead of ICE blindly retrying the same wrong action, this module
diagnoses the failure type first so RecoveryWaterfall can jump directly
to the correct strategy rather than trying all 9 in blind order.

ErrorClass taxonomy
-------------------
  ELEMENT_NOT_FOUND   click target disappeared / never appeared
  WRONG_ELEMENT       click landed on a different element
  NETWORK_TIMEOUT     HTTP / socket timeout in API or browser call
  APP_CRASHED         target window closed, process died
  PERMISSION_DENIED   UAC prompt / access denied / admin required
  LOOP_DETECTED       same screen state for 2+ consecutive steps
  LOADING_TIMEOUT     spinner / loading text visible for > threshold
  CONTENT_MISMATCH    expected OCR text not found after action
  STATE_CONFLICT      app is in a modal/dialog that blocks the action
  UNKNOWN             none of the above matched

Usage
-----
    from ice.error_classifier import classify_error, ErrorClass
    cls = classify_error(screenshot, exception, action)
    if cls == ErrorClass.LOADING_TIMEOUT:
        # wait and retry, don't try alternative workflow yet
"""

from __future__ import annotations

from enum import Enum
from typing import TYPE_CHECKING

from loguru import logger

if TYPE_CHECKING:
    from PIL import Image


class ErrorClass(Enum):
    ELEMENT_NOT_FOUND = "element_not_found"
    WRONG_ELEMENT     = "wrong_element"
    NETWORK_TIMEOUT   = "network_timeout"
    APP_CRASHED       = "app_crashed"
    PERMISSION_DENIED = "permission_denied"
    LOOP_DETECTED     = "loop_detected"
    LOADING_TIMEOUT   = "loading_timeout"
    CONTENT_MISMATCH  = "content_mismatch"
    STATE_CONFLICT    = "state_conflict"
    UNKNOWN           = "unknown"


# ── Keyword rule tables (all lowercase) ──────────────────────────────────────

_NETWORK_KW = [
    "timeout", "timed out", "connection refused", "connection reset",
    "no internet", "dns", "502", "503", "504", "err_connection",
    "err_internet_disconnected", "could not connect", "network error",
    "requests.exceptions", "httpx", "socket",
]

_PERMISSION_KW = [
    "access denied", "permission denied", "administrator", "uac",
    "not authorized", "unauthorized", "403", "forbidden",
    "elevation required", "run as admin", "requires elevated",
]

_LOADING_KW = [
    "loading...", "please wait", "fetching", "processing...",
    "spinner", "loading results", "just a moment",
]

_CRASH_KW = [
    "not responding", "has stopped working", "application error",
    "crashed", "fatal error", "program closed", "process exited",
    "winappdriver", "element is no longer valid",
]

_STATE_CONFLICT_KW = [
    "modal", "dialog is blocking", "focus lost", "another window",
    "element is not interactable", "element not interactable",
    "disabled", "readonly", "element not visible",
]

_CONTENT_MISMATCH_KW = [
    "expected text not found", "ocr mismatch", "verification failed",
    "expected visual not found", "success=false",
]


def _ocr_safe(screenshot: "Image.Image | None") -> str:
    """Extract OCR text from screenshot without crashing if OCR fails."""
    if screenshot is None:
        return ""
    try:
        from ice.ocr import extract_text
        return extract_text(screenshot).lower()
    except Exception:
        return ""


def classify_error(
    screenshot: "Image.Image | None",
    exception: Exception | str | None,
    action: dict,
    ocr_text: str | None = None,
    verifier_reason: str = "",
    error_msg: str = "",
) -> ErrorClass:
    """
    Classify the failure type from available signals.

    All classification is local (no LLM, no network) and completes in < 5ms.

    Args:
        screenshot:      Current screen PIL image (may be None).
        exception:       The Python exception that was raised (may be None).
        action:          The action dict {action, params} that failed.
        ocr_text:        Pre-computed OCR string to avoid double-OCR (optional).
        verifier_reason: The 'reason' string from verifier.verify_action() (optional).
        error_msg:       Explicit error message string (optional).

    Returns:
        ErrorClass enum value.
    """
    exc_str   = str(exception).lower() if exception else ""
    err_str   = str(error_msg).lower() if error_msg else ""
    screen_t  = ocr_text.lower() if ocr_text else _ocr_safe(screenshot)
    verify_t  = verifier_reason.lower()
    combined  = f"{exc_str} {err_str} {screen_t} {verify_t}".strip()

    # ── 1. Network / connectivity issues ─────────────────────────────────────
    if any(k in combined for k in _NETWORK_KW):
        logger.debug("[ErrorClassifier] → NETWORK_TIMEOUT")
        return ErrorClass.NETWORK_TIMEOUT

    # ── 2. Permission / access denied ────────────────────────────────────────
    if any(k in combined for k in _PERMISSION_KW):
        logger.debug("[ErrorClassifier] → PERMISSION_DENIED")
        return ErrorClass.PERMISSION_DENIED

    # ── 3. App crash / window gone ───────────────────────────────────────────
    if any(k in combined for k in _CRASH_KW):
        logger.debug("[ErrorClassifier] → APP_CRASHED")
        return ErrorClass.APP_CRASHED

    # ── 4. Loading / spinner detected ────────────────────────────────────────
    if any(k in screen_t for k in _LOADING_KW):
        logger.debug("[ErrorClassifier] → LOADING_TIMEOUT")
        return ErrorClass.LOADING_TIMEOUT

    # ── 5. Modal / state conflict ─────────────────────────────────────────────
    if any(k in combined for k in _STATE_CONFLICT_KW):
        logger.debug("[ErrorClassifier] → STATE_CONFLICT")
        return ErrorClass.STATE_CONFLICT

    # ── 6. Content / OCR mismatch (verifier said success=false) ──────────────
    if any(k in combined for k in _CONTENT_MISMATCH_KW):
        logger.debug("[ErrorClassifier] → CONTENT_MISMATCH")
        return ErrorClass.CONTENT_MISMATCH

    # ── 7. Click action with no visible effect → element gone ────────────────
    if action.get("action") in {"click", "double_click", "right_click"}:
        logger.debug("[ErrorClassifier] → ELEMENT_NOT_FOUND (click with no visible result)")
        return ErrorClass.ELEMENT_NOT_FOUND

    # ── 8. Type action with no text field visible ─────────────────────────────
    if action.get("action") == "type":
        logger.debug("[ErrorClassifier] → WRONG_ELEMENT (type action failed)")
        return ErrorClass.WRONG_ELEMENT

    logger.debug("[ErrorClassifier] → UNKNOWN (no pattern matched)")
    return ErrorClass.UNKNOWN


# ── Strategy hint mapping ─────────────────────────────────────────────────────
# Tells RecoveryWaterfall which strategies to prioritise for each error class.
# RecoveryWaterfall still tries all strategies in order, but can reorder based on this.

STRATEGY_HINTS: dict[ErrorClass, list[str]] = {
    ErrorClass.ELEMENT_NOT_FOUND: ["vision_redetect", "scroll_reveal", "zoom_in_click"],
    ErrorClass.WRONG_ELEMENT:     ["vision_redetect", "alternative_workflow"],
    ErrorClass.NETWORK_TIMEOUT:   ["retry_same", "alternative_workflow", "ask_user"],
    ErrorClass.APP_CRASHED:       ["full_replan", "ask_user"],
    ErrorClass.PERMISSION_DENIED: ["keyboard_shortcut", "ask_user"],
    ErrorClass.LOADING_TIMEOUT:   ["retry_same"],   # just wait and retry
    ErrorClass.STATE_CONFLICT:    ["keyboard_shortcut", "vision_redetect", "scroll_reveal"],
    ErrorClass.CONTENT_MISMATCH:  ["vision_redetect", "alternative_workflow"],
    ErrorClass.LOOP_DETECTED:     ["full_replan", "ask_user"],
    ErrorClass.UNKNOWN:           [],  # use default waterfall order
}
