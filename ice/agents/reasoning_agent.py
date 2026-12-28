"""
ice/agents/reasoning_agent.py
─────────────────────────────
Specialist Reasoning Agent.

Responsibilities:
  - Takes a WorldState snapshot and the current plan step
  - Calls reason.decide() (Tier-1 text LLM → Tier-2/3 Vision if needed)
  - Attaches a confidence score to the decision
  - Returns an ActionDecision dataclass (action, params, thought, confidence)

This agent is the ONLY one that calls the LLM. All routing, execution,
and verification is handled by other specialist agents.
"""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from typing import Any

from loguru import logger
from PIL import Image

import ice.reason as reason
from ice.world_model import WorldState, CONFIDENCE_ESCALATE_VISION


@dataclass
class ActionDecision:
    """The output of the Reasoning Agent — a single decided action."""
    action: str
    params: dict = field(default_factory=dict)
    thought: str = ""
    confidence: float = 1.0   # 0.0 = total uncertainty, 1.0 = absolutely certain
    tier_used: int = 1         # Which LLM tier resolved this (1=text, 2=vision, 3=fallback)
    raw_response: dict = field(default_factory=dict)

    @property
    def needs_vision_verification(self) -> bool:
        return self.confidence < CONFIDENCE_ESCALATE_VISION

    def to_act_dict(self) -> dict:
        """Convert to the format expected by act.execute()."""
        return {"action": self.action, "params": self.params}


class ReasoningAgent:
    """
    Wraps reason.decide() and enriches the output with a confidence score.
    """

    def decide(
        self,
        screenshot: Image.Image,
        world_state: WorldState,
        step_data: dict,
        task_history: list[dict],
        window_context: dict,
    ) -> ActionDecision:
        """
        Run the LLM reasoning pipeline and return an ActionDecision.

        Args:
            screenshot:     Annotated PIL image from VisionAgent
            world_state:    Current shared world state
            step_data:      The current plan step dict {action, expect_ocr, expect_visual}
            task_history:   List of past step records for context
            window_context: OS window info from window_context.py

        Returns:
            ActionDecision with action, params, thought, confidence
        """
        # Build enriched command with WorldState summary
        enriched_step = dict(step_data)
        enriched_step["world_context"] = world_state.summary()

        # Phase 11: 4-Role Cognitive Council Deliberation
        council_verdict = None
        try:
            from ice.kernel.council import get_council
            scene_sum = (
                world_state.scene_graph.to_llm_summary()
                if hasattr(world_state, "scene_graph") and world_state.scene_graph
                else ""
            )
            temp_sum = ""
            try:
                from ice.temporal_vision import get_temporal
                temp_sum = get_temporal().summarize_for_llm()
            except Exception:
                pass

            task_name = str(step_data.get("action") or getattr(world_state, "current_goal", ""))
            council_verdict = get_council().deliberate(
                task_text=task_name,
                active_app=getattr(world_state, "active_app", ""),
                window_title=getattr(world_state, "active_window_title", ""),
                scene_summary=scene_sum,
                temporal_summary=temp_sum,
            )
            enriched_step["council"] = council_verdict.to_llm_prompt_snippet()
            logger.info(f"[ReasoningAgent] Council verdict: {council_verdict.risk_level.upper()} risk | conf={council_verdict.confidence:.2f}")
        except Exception as _c_exc:
            logger.debug(f"[ReasoningAgent] Council deliberation error (non-fatal): {_c_exc}")

        try:
            raw_dict = reason.decide(
                screenshot=screenshot,
                command=json.dumps(enriched_step),
                history=task_history,
                window_context=window_context,
                elements=[element.to_dict() for element in world_state.detected_elements],
                ocr_text=world_state.last_ocr_text,
                world_state=world_state,
            )
        except Exception as e:
            logger.error(f"[ReasoningAgent] LLM call failed: {e}")
            raise

        action = raw_dict.get("action", "wait")
        params = raw_dict.get("params", {})
        thought = raw_dict.get("thought", "")
        tier = raw_dict.get("_tier", 1)

        # ── Confidence estimation ─────────────────────────────────────────────
        # Rule-based heuristic until we have logprobs from the LLM:
        # - Vision-resolved actions are inherently higher confidence
        # - Actions with very specific element IDs are high confidence
        # - Hotkeys/URLs are deterministic → max confidence
        # - "wait" or "done" when nothing else makes sense → lower confidence
        confidence = self._estimate_confidence(action, params, thought, tier, world_state)

        decision = ActionDecision(
            action=action,
            params=params,
            thought=thought,
            confidence=confidence,
            tier_used=tier,
            raw_response=raw_dict,
        )

        logger.info(
            f"[ReasoningAgent] Decision: {action}({params}) "
            f"| conf={confidence:.2f} | tier={tier}"
        )
        return decision

    def _estimate_confidence(
        self,
        action: str,
        params: dict,
        thought: str,
        tier: int,
        world_state: WorldState,
    ) -> float:
        """
        Rule-based confidence scoring until LLM logprobs are available.
        """
        # Deterministic actions → very high confidence
        if action in ("hotkey", "open_url", "open_app", "type", "scroll", "done", "wait"):
            return 0.92

        # Vision-resolved click with specific element → high confidence
        if action == "click" and "element_id" in params:
            element_id = params["element_id"]
            el = world_state.get_element(element_id)
            if el:
                # Weight by YOLO detection confidence
                return min(0.90, 0.60 + el.confidence * 0.35)
            return 0.60  # Element ID given but not found in WorldState → lower

        # Coordinate clicks without element ID → lower (pure vision guess)
        if action == "click" and "x" in params and "element_id" not in params:
            return 0.55

        # require_vision signal → tier escalation needed, low confidence pre-escalation
        if action == "require_vision":
            return 0.20

        # Generic fallback
        return 0.75
