"""
ice/kernel/model_router.py
─────────────────────────
Adaptive Model Router for the ICE Cognitive Kernel.

Decides which inference tier to use based on:
  - Task complexity score
  - Uncertainty level (from beliefs)
  - Risk level of action
  - Required modality (text vs vision)
  - Current provider health
  - Latency budget

Routing tiers:
  TIER_LOCAL:  Deterministic shortcut / regex rule (0ms)
  TIER_FAST:   Groq text model - groq/compound (~300ms)
  TIER_VISION: OpenRouter vision model - qwen2.5-vl (~2s)
  TIER_STRONG: OpenRouter + Gemini fallback for complex reasoning (~3s)
"""

from __future__ import annotations

from enum import Enum
from typing import Any, Dict, Optional
from loguru import logger


class InferenceTier(str, Enum):
    LOCAL = "LOCAL"          # Deterministic, no model needed
    FAST = "FAST"            # Groq text model
    VISION = "VISION"        # Vision model (screenshot analysis)
    STRONG = "STRONG"        # Strongest available model for hard cases


class RoutingDecision:
    def __init__(
        self,
        tier: InferenceTier,
        reason: str,
        needs_screenshot: bool = False,
        needs_ocr: bool = False,
        needs_elements: bool = False,
    ) -> None:
        self.tier = tier
        self.reason = reason
        self.needs_screenshot = needs_screenshot
        self.needs_ocr = needs_ocr
        self.needs_elements = needs_elements


class ModelRouter:
    """
    Routes task+observation to the cheapest sufficient inference tier.
    
    Principle:
      minimum necessary cognition + maximum necessary reliability
    """

    # Actions that NEVER need a vision model
    _TEXT_ONLY_ACTIONS = {
        "speak", "wait", "hotkey", "open_app", "open_url",
        "mcp_call", "whatsapp_send_message", "whatsapp_send_media",
    }
    # Actions that ALWAYS need visual context
    _VISION_REQUIRED_ACTIONS = {
        "click", "double_click", "right_click", "drag",
        "click_by_role", "fill_by_label", "read_text",
    }

    def route(
        self,
        prompt: str,
        last_action_type: Optional[str] = None,
        failure_streak: int = 0,
        uncertainty: float = 0.0,
        active_window: Optional[str] = None,
    ) -> RoutingDecision:
        """
        Determine the appropriate inference tier for the current OODA decision step.
        """
        lower = prompt.lower()

        # Pure text tasks: no screenshot needed
        text_signals = [
            "email", "gmail", "calendar", "send message",
            "whatsapp", "search for", "open ", "calculate",
        ]
        is_pure_text = any(sig in lower for sig in text_signals)

        # High uncertainty or repeated failures -> escalate to vision
        if failure_streak >= 2 or uncertainty > 0.6:
            logger.debug(f"[ModelRouter] Escalating to VISION: failure_streak={failure_streak}, uncertainty={uncertainty:.2f}")
            return RoutingDecision(
                tier=InferenceTier.VISION,
                reason=f"High uncertainty ({uncertainty:.2f}) or failures ({failure_streak}) require visual grounding.",
                needs_screenshot=True,
                needs_ocr=True,
                needs_elements=True,
            )

        # Pure text task with no prior failures
        if is_pure_text and failure_streak == 0:
            return RoutingDecision(
                tier=InferenceTier.FAST,
                reason="Text-only task detected; no visual context needed.",
                needs_screenshot=False,
                needs_ocr=False,
                needs_elements=False,
            )

        # GUI interactions always need vision
        gui_signals = ["click", "type into", "button", "find", "select", "screenshot", "window"]
        needs_gui = any(sig in lower for sig in gui_signals)
        if needs_gui:
            return RoutingDecision(
                tier=InferenceTier.VISION,
                reason="GUI interaction requires visual grounding.",
                needs_screenshot=True,
                needs_ocr=True,
                needs_elements=True,
            )

        # Default: FAST tier with screenshot for orientation
        return RoutingDecision(
            tier=InferenceTier.FAST,
            reason="Standard task: using fast text model with basic context.",
            needs_screenshot=True,
            needs_ocr=False,
            needs_elements=False,
        )

    def should_verify(
        self,
        action_type: str,
        risk_level: str = "LOW",
        is_milestone: bool = False,
    ) -> bool:
        """Determine if a post-action verification call to VLM is warranted."""
        if risk_level in ("HIGH", "IRREVERSIBLE"):
            return True
        if is_milestone:
            return True
        if action_type in ("save_file", "write_file", "submit_form", "send_message"):
            return True
        return False


# Singleton
_router: Optional[ModelRouter] = None

def get_model_router() -> ModelRouter:
    global _router
    if _router is None:
        _router = ModelRouter()
    return _router
