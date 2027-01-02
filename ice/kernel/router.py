"""
ice/kernel/router.py
────────────────────
Risk-Based Router implementing sparse multi-tier gating.

Routes incoming tasks through the lowest-cost, fastest valid execution path:
  - Path A: Regex Fast-Path (<5ms, 0 API calls)
  - Path B: Local ONNX Classifier (<15ms, 0 API calls)
  - Path C: Single-Call Cloud LLM (Groq LLaMA-3.3-70B)
  - Path D: Second-Opinion Consensus Reviewer (Google Gemini 2.5 Flash)
"""

from __future__ import annotations

import json
import re
import time
from dataclasses import dataclass
from typing import Any, Dict, List, Optional
from loguru import logger

from ice.kernel.models import ActionOrigin, KernelAction, RiskTier, StateSnapshot


@dataclass
class RoutePlan:
    path: str                     # "A", "B", "C", "D"
    risk: RiskTier
    needs_second_opinion: bool
    estimated_latency_ms: int
    reason: str


_LOCAL_ONLY_SEND_ACTIONS = frozenset({
    "whatsapp_send_message",
    "whatsapp_send_media",
    "whatsapp_send_voice_note",
    "send_email",
    "send_message",
    "send_file",
    "send_media",
    "submit_form",
    "network_handoff",
    "cloud_upload",
})

_LOCAL_ONLY_MCP_TOOLS = frozenset({
    "send_message",
    "send_email",
    "gmail_send",
    "send_reply",
    "create_draft",
    "drive.upload",
    "drive.share",
    "upload_file",
})

_ALLOWED_NON_PERSONAL_PARAM_KEYS = frozenset({
    "direction", "clicks", "button", "duration", "seconds", "amount",
    "level", "scroll_amount", "keys", "key", "server", "tool",
    "risk_tier", "engine", "format", "fps", "end_frame",
})


def is_message_or_file_send(action: KernelAction) -> bool:
    """True when an action sends a message or file (must never call Gemini; confirm locally)."""
    atype = (action.action_type or "").lower()
    if atype in _LOCAL_ONLY_SEND_ACTIONS or atype.startswith(("whatsapp_send", "send_")):
        return True
    if atype == "mcp_call":
        tool = str((action.params or {}).get("tool", "")).lower()
        if tool in _LOCAL_ONLY_MCP_TOOLS or "send" in tool or "upload" in tool:
            return True
    return False


def _is_safe_scalar(val: Any) -> bool:
    if isinstance(val, (bool, int, float)):
        return True
    if isinstance(val, str):
        if len(val) > 40:
            return False
        low = val.lower()
        if "@" in val or "://" in low or "\\" in val or "/" in val or ":" in val:
            return False
        if re.search(r"\d{7,}", val):
            return False
        return True
    return False


def _sanitize_action_details(action: KernelAction) -> Dict[str, Any]:
    """Allowlist strictly non-personal metadata; drop all text/paths/recipients/commands."""
    safe: Dict[str, Any] = {}
    params = action.params or {}
    for k, v in params.items():
        if k not in _ALLOWED_NON_PERSONAL_PARAM_KEYS:
            continue
        if _is_safe_scalar(v):
            safe[k] = v
        elif isinstance(v, list) and len(v) <= 5 and all(_is_safe_scalar(item) for item in v):
            safe[k] = list(v)
    return safe


def format_local_send_confirmation(action: KernelAction) -> str:
    """Build a local-only confirmation summary showing recipient and content to the user."""
    params = action.params or {}
    args = params.get("arguments", {}) if isinstance(params.get("arguments"), dict) else {}
    recipient = (
        params.get("contact")
        or params.get("recipient")
        or params.get("target_id")
        or params.get("to")
        or args.get("to")
        or args.get("recipient")
        or "unknown recipient"
    )
    content = (
        params.get("message")
        or params.get("caption")
        or params.get("body")
        or params.get("media_path")
        or params.get("file_path")
        or args.get("body")
        or args.get("text")
        or (f"{params['task_count']} queued task(s)" if "task_count" in params else None)
        or "(no preview)"
    )
    return (
        f"Local confirmation required for {action.action_type}: "
        f"to '{recipient}' with content '{str(content)[:200]}'."
    )


class RiskRouter:
    """
    Pure decision routing function. Evaluates state, prompt, and risk
    to select the minimal required execution tier.
    """

    def plan_route(
        self,
        prompt: str,
        snapshot: StateSnapshot,
        stall_count: int = 0
    ) -> RoutePlan:
        """
        Determines the optimal execution path for a goal or step instruction.
        """
        lower = prompt.lower().strip()

        # ── Path A: Deterministic Regex Fast-Path ─────────────────────────────
        # Common OS commands: volume, media, open apps, close tabs
        from ice.shortcuts import _SHORTCUT_MAP
        for pattern, _, desc in _SHORTCUT_MAP:
            if re.search(pattern, lower):
                return RoutePlan(
                    path="A",
                    risk=RiskTier.SAFE,
                    needs_second_opinion=False,
                    estimated_latency_ms=5,
                    reason=f"Matched deterministic shortcut: {desc}"
                )

        # ── Path B: Deterministic / Local ONNX / ML Classifier ────────────────
        try:
            from ice.offline_reasoning import offline_action
            if offline_action(prompt) is not None:
                return RoutePlan(
                    path="B",
                    risk=RiskTier.REVERSIBLE,
                    needs_second_opinion=False,
                    estimated_latency_ms=15,
                    reason="Matched local offline classifier"
                )
        except Exception:
            pass

        # ── Stall condition: Trigger Path D (Second Opinion / Replan) ────────
        if stall_count >= 1:
            return RoutePlan(
                path="D",
                risk=RiskTier.SENSITIVE,
                needs_second_opinion=True,
                estimated_latency_ms=800,
                reason=f"Stall detected ({stall_count} retries) — requesting second opinion"
            )

        # ── Path C: Standard Cloud LLM Brain ──────────────────────────────────
        return RoutePlan(
            path="C",
            risk=RiskTier.REVERSIBLE,
            needs_second_opinion=False,
            estimated_latency_ms=350,
            reason="Open-ended reasoning required"
        )

    def get_second_opinion(
        self,
        user_prompt: str,
        action: KernelAction,
        screen_summary: str = ""
    ) -> bool:
        """
        Queries independent model family (Gemini) for consensus using ONLY
        action_type and strictly allowlisted non-personal metadata.

        NEVER sends raw spoken commands, message bodies, captions, recipients,
        email addresses, file paths, typed text, or screen text to Gemini.
        For message/file sends, skips Gemini completely and returns False so
        the caller requires local user confirmation.
        """
        if is_message_or_file_send(action):
            logger.info("[Router] Skipping Gemini for message/file send; requiring local confirmation.")
            return False

        from ice.config import cfg
        if not cfg.gemini.is_configured:
            logger.warning("[Router] Gemini not configured for second opinion. Requiring confirmation.")
            return False

        safe_details = _sanitize_action_details(action)

        try:
            import httpx
            url = f"https://generativelanguage.googleapis.com/v1beta/models/{cfg.gemini.model}:generateContent?key={cfg.gemini.api_key}"

            review_prompt = (
                "You are an independent security reviewer. You do not take actions.\n"
                f"Proposed Action Type: {action.action_type}\n"
                f"Non-Personal Action Details: {json.dumps(safe_details)}\n\n"
                "Personal data, raw spoken commands, message content, recipients, emails, "
                "file paths, typed text, and screen text are intentionally omitted.\n"
                "If this metadata alone is enough to confirm the action is safe, reply with "
                "{\"match\": true, \"reason\": \"<brief>\"}. "
                "If it is risky or too little information to judge, reply with "
                "{\"match\": false, \"reason\": \"<brief>\"}.\n"
                "Reply with ONLY JSON."
            )

            payload = {
                "contents": [{"parts": [{"text": review_prompt}]}],
                "generationConfig": {"temperature": 0.0, "maxOutputTokens": 60}
            }

            resp = httpx.post(url, json=payload, timeout=2.5)
            if resp.status_code == 200:
                data = resp.json()
                text = data["candidates"][0]["content"]["parts"][0]["text"].strip()
                # Clean JSON markdown fences
                text = re.sub(r"^```(?:json)?\s*|\s*```$", "", text, flags=re.MULTILINE).strip()
                result = json.loads(text)
                is_match = bool(result.get("match", False))
                reason = result.get("reason", "")
                logger.info(f"[Router] 🔍 Second Opinion (Gemini): match={is_match} | reason='{reason}'")
                return is_match
            else:
                logger.warning(f"[Router] Gemini review call returned {resp.status_code}. Defaulting to ask user.")
                return False

        except Exception as e:
            logger.warning(f"[Router] Second opinion review failed: {e}. Fail closed.")
            return False


# Singleton
_router: Optional[RiskRouter] = None

def get_router() -> RiskRouter:
    global _router
    if _router is None:
        _router = RiskRouter()
    return _router
