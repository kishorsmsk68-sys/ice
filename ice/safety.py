"""
ice/safety.py
─────────────
Safety Gatekeeper for Ice AI.

Prevents the agent from executing risky actions without explicit human approval.
Risky actions include: sending messages, making purchases, deleting data,
logging in, running scripts, and modifying files.
"""

from __future__ import annotations

import builtins
import json
import re
from typing import Any, Callable
from loguru import logger
from ice.speak import say


# Keywords that suggest a risky action if found in the OCR context, action string, or params
RISKY_KEYWORDS = {
    "send", "submit", "delete", "remove", "buy", "pay", "checkout",
    "login", "password", "banking", "transfer", "confirm", "format",
    "terminal", "cmd", "powershell", "bash", "script", "run_python", "run_blender_script"
}

RISKY_ACTIONS = {
    "send", "submit", "delete", "remove", "buy", "pay", "checkout",
    "format", "terminal", "run_python", "run_blender_script", "open_app",
}

ApprovalHandler = Callable[[str, dict[str, Any], str], bool]
_approval_handler: ApprovalHandler | None = None
_approved_actions: set[str] = set()


def set_approval_handler(handler: ApprovalHandler | None) -> None:
    """Install a UI approval callback; ``None`` restores the default prompt."""
    global _approval_handler
    _approval_handler = handler


def clear_approval_handler() -> None:
    """Restore the default terminal approval behavior."""
    set_approval_handler(None)


def _risky_reason(action: str, params: dict[str, Any], context_text: str) -> str:
    """Return a reason for blocking, or an empty string for a safe action."""
    action_lower = str(action).lower()
    if action_lower == "batch":
        for subaction in params.get("actions", []):
            if not isinstance(subaction, dict):
                continue
            nested_reason = _risky_reason(
                str(subaction.get("action", "")),
                subaction.get("params", {}) or {},
                context_text,
            )
            if nested_reason:
                return f"Batch contains a protected action: {nested_reason}"

    if action_lower in RISKY_ACTIONS:
        return f"Action type '{action}' is inherently risky."

    finalize_contexts = {
        "send", "submit", "checkout", "payment", "pay", "billing", "confirm",
        "transfer", "message input", "chat input", "type a message", "compose",
        "reply", "login", "password", "sign in", "sign up", "register",
        "form", "survey", "feedback",
    }
    if action_lower == "hotkey":
        keys = [str(k).lower() for k in params.get("keys", [])]
        if "enter" in keys or "return" in keys:
            ctx_lower = (context_text or "").lower()
            if any(value in ctx_lower for value in finalize_contexts):
                return f"Finalizing hotkey '{'+'.join(keys)}' in a send/submit context."

    if action_lower == "type" and params.get("enter", False):
        ctx_lower = (context_text or "").lower()
        if any(value in ctx_lower for value in finalize_contexts):
            return "Type+Enter in a send/submit context."

    step_ctx = context_text or ""
    if "CURRENT STEP:" in step_ctx and "GOAL:" in step_ctx:
        step_ctx = step_ctx.split("GOAL:")[0]

    # For 'type' actions: ONLY check the step context / action name, NOT the text being typed.
    # Scanning email body content for keywords like 'send' causes constant false positives
    # (e.g. 'Unsubscribe' contains 'send', marketing emails contain 'send us feedback', etc.)
    if action_lower == "type":
        searchable = " ".join((
            str(step_ctx),
            str(action or ""),
        )).lower()
    else:
        searchable = " ".join(
            (
                str(step_ctx),
                str(action or ""),
                json.dumps(params, default=str, ensure_ascii=True),
            )
        ).lower()

    for keyword in RISKY_KEYWORDS:
        # Use word-boundary matching to avoid false positives:
        # 'send' should NOT match 'Unsubscribe', 'sender', 'spending', etc.
        if re.search(r'\b' + re.escape(keyword) + r'\b', searchable):
            return f"Risky keyword '{keyword}' found in the proposed action context."
    return ""



def action_risk_reason(action: str, params: dict[str, Any], context_text: str = "") -> str:
    """Expose the safety classification for telemetry and evaluation adapters."""
    return _risky_reason(action, params, context_text)


def check_action_safety(
    action: str,
    params: dict[str, Any],
    context_text: str = "",
    approval_handler: ApprovalHandler | None = None,
) -> bool:
    """
    Check if the proposed action is risky.
    If it is, prompt the user for permission via console input.
    """
    # Create a stable fingerprint for this action + params
    action_fingerprint = f"{action}:{json.dumps(params, sort_keys=True)}"
    if action_fingerprint in _approved_actions:
        return True

    trigger_reason = _risky_reason(action, params, context_text)
    if not trigger_reason:
        return True

    # Action is risky. Ask for permission.
    logger.warning(f"[Safety] 🛑 RISKY ACTION DETECTED: {trigger_reason}")
    logger.warning(f"[Safety] Pending Action: {action}({params})")
    
    say("I need your approval before continuing.")
    
    handler = approval_handler or _approval_handler
    if handler is not None:
        try:
            approved = bool(handler(action, params, trigger_reason))
        except Exception as exc:
            logger.error(f"[Safety] Approval handler failed: {exc}")
            approved = False
        logger.info(f"[Safety] UI approval result: {'approved' if approved else 'denied'}.")
        if approved:
            _approved_actions.add(action_fingerprint)
        return approved

    try:
        ans = builtins.input(f"\n[SAFETY GATE] Allow execution of {action}? (y/N): ").strip().lower()
        approved = ans in ("y", "yes")
        if approved:
            _approved_actions.add(action_fingerprint)
        return approved
    except (EOFError, KeyboardInterrupt):
        logger.error("[Safety] Input interrupted. Denying execution by default.")
        return False
