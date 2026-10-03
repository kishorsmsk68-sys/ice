"""
ice/critic.py
─────────────
Self-Critic Engine (Phase 6).

After the Verifier says "success", the Critic asks a second question:
"Was that the CORRECT action given the plan goal and world state?"

This catches planning errors BEFORE they cascade. For example:
  - Verifier: "Yes, a click happened and the screen changed" ✓
  - Critic: "But the click opened the wrong app" ✗ → Recovery triggered

Uses a fast Tier-1 text LLM (no vision needed — cheap and fast).
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Optional

from loguru import logger

from ice.world_model import WorldState


@dataclass
class CritiqueResult:
    """Output of the Self-Critic analysis."""
    correct: bool
    reasoning: str
    better_action: Optional[str] = None
    confidence: float = 1.0


def critique(
    world_state: WorldState,
    decision,           # ActionDecision (avoid circular import)
    step_data: dict,
    verification,       # VerificationResult
) -> CritiqueResult:
    """
    Run a fast self-critique pass after a verified action.

    Args:
        world_state:    Current shared world state
        decision:       The ActionDecision that was executed
        step_data:      The planner step {action, expect_ocr, expect_visual}
        verification:   The VerificationResult from verifier_agent

    Returns:
        CritiqueResult(correct, reasoning, better_action)
    """
    from ice.reason import brain_complete

    goal = step_data.get("action", world_state.current_goal)
    expect_vis = step_data.get("expect_visual", "")
    action_taken = f"{decision.action}({decision.params})"
    world_summary = world_state.summary()

    prompt = f"""You are a Self-Critic for an AI desktop agent. Evaluate whether the right action was taken.

GOAL OF THIS STEP: {goal}
EXPECTED VISUAL OUTCOME: {expect_vis}
ACTION TAKEN: {action_taken}
THOUGHT: {decision.thought}
CURRENT WORLD STATE: {world_summary}
VERIFICATION RESULT: {verification.reason}

Was this the correct action to achieve the goal? Could a better action have been taken?
Reply ONLY with JSON: {{"correct": true/false, "reasoning": "brief reason", "better_action": "alternative action or null"}}"""

    try:
        raw = brain_complete(prompt, max_tokens=200)

        import json, re
        cleaned = re.sub(r"^```(?:json)?\s*", "", raw.strip(), flags=re.MULTILINE)
        cleaned = re.sub(r"\s*```$", "", cleaned.strip(), flags=re.MULTILINE).strip()
        result = json.loads(cleaned)

        return CritiqueResult(
            correct=result.get("correct", True),
            reasoning=result.get("reasoning", ""),
            better_action=result.get("better_action"),
            confidence=0.85,
        )

    except Exception as e:
        logger.debug(f"[Critic] Critique failed (non-fatal): {e}")
        # On failure, assume correct to avoid blocking
        return CritiqueResult(correct=True, reasoning="Critique unavailable", confidence=0.5)
