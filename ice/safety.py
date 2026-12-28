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
import threading
import time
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


class ApprovedActionCache:
    """Thread-safe, bounded, TTL-expiring, task-scoped cache for approved actions."""

    def __init__(self, max_size: int = 128, default_ttl_s: float = 300.0) -> None:
        self._max_size = max_size
        self._default_ttl_s = default_ttl_s
        self._cache: dict[str, tuple[float, str | None]] = {}  # fingerprint -> (expiry_monotonic, task_id)
        self._lock = threading.Lock()

    def add(self, fingerprint: str, task_id: str | None = None, ttl_s: float | None = None) -> None:
        with self._lock:
            self._purge_expired()
            if len(self._cache) >= self._max_size:
                oldest_key = min(self._cache.keys(), key=lambda k: self._cache[k][0])
                del self._cache[oldest_key]
            ttl = ttl_s if ttl_s is not None else self._default_ttl_s
            self._cache[fingerprint] = (time.monotonic() + ttl, task_id)

    def contains(self, fingerprint: str, task_id: str | None = None) -> bool:
        with self._lock:
            if fingerprint not in self._cache:
                return False
            expiry, entry_task_id = self._cache[fingerprint]
            if time.monotonic() > expiry:
                del self._cache[fingerprint]
                return False
            if task_id is not None and entry_task_id is not None and entry_task_id != task_id:
                return False
            return True

    def __contains__(self, fingerprint: str) -> bool:
        return self.contains(fingerprint)

    def clear(self, task_id: str | None = None) -> None:
        with self._lock:
            if task_id is None:
                self._cache.clear()
            else:
                self._cache = {k: v for k, v in self._cache.items() if v[1] != task_id}

    def _purge_expired(self) -> None:
        now = time.monotonic()
        expired = [k for k, (exp, _) in self._cache.items() if now > exp]
        for k in expired:
            del self._cache[k]


_approved_actions = ApprovedActionCache()


def clear_approved_actions(task_id: str | None = None) -> None:
    """Clear cached action approvals globally or for a specific task."""
    _approved_actions.clear(task_id=task_id)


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
    task_id: str | None = None,
) -> bool:
    """
    Check if the proposed action is risky.
    If it is, prompt the user for permission via console input.
    """
    # Create a stable fingerprint for this action + params
    action_fingerprint = f"{action}:{json.dumps(params, sort_keys=True)}"
    if _approved_actions.contains(action_fingerprint, task_id=task_id):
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
            _approved_actions.add(action_fingerprint, task_id=task_id)
        return approved

    try:
        ans = builtins.input(f"\n[SAFETY GATE] Allow execution of {action}? (y/N): ").strip().lower()
        approved = ans in ("y", "yes")
        if approved:
            _approved_actions.add(action_fingerprint, task_id=task_id)
        return approved
    except (EOFError, KeyboardInterrupt):
        logger.error("[Safety] Input interrupted. Denying execution by default.")
        return False
