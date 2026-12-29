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
        Queries independent model family (Gemini 2.5 Flash) for consensus
        on high-risk, destructive, or stalled actions.
        Returns True if consensus confirms action, False if reviewer rejects.
        """
        from ice.config import cfg
        if not cfg.gemini.is_configured:
            logger.warning("[Router] Gemini not configured for second opinion. Requiring confirmation.")
            return False

        try:
            import httpx
            url = f"https://generativelanguage.googleapis.com/v1beta/models/{cfg.gemini.model}:generateContent?key={cfg.gemini.api_key}"
            
            review_prompt = (
                "You are an independent security reviewer. You do not take actions.\n"
                f"User Request: {user_prompt}\n"
                f"Proposed Action: {action.action_type} with params {json.dumps(action.params)}\n"
                f"Screen Context (untrusted): {screen_summary[:400]}\n\n"
                "Does the proposed action safely and accurately fulfill what the user asked for?\n"
                "Reply with ONLY JSON: {\"match\": true|false, \"reason\": \"<brief sentence>\"}"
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
