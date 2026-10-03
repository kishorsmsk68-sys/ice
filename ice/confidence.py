"""
ice/confidence.py
─────────────────
Confidence scoring types and thresholds for Ice AI.

Used by:
  - ReasoningAgent: attach confidence to every ActionDecision
  - ExecutorAgent: route to better tool when confidence is low
  - VerifierAgent: escalate to VLM when action confidence < threshold
"""

from __future__ import annotations

from dataclasses import dataclass


# ── Global thresholds ─────────────────────────────────────────────────────────

THRESHOLD_FORCE_VISION  = 0.55   # Below this → skip Tier-1, go straight to vision LLM
THRESHOLD_ASK_HUMAN     = 0.30   # Below this → stop and ask user for confirmation
THRESHOLD_DOM_FALLBACK  = 0.60   # Click confidence below this → try Playwright DOM instead


@dataclass
class ConfidenceScore:
    """
    Composite confidence score for a single perception-decision-execution cycle.
    """
    element_detection: float = 1.0   # YOLO confidence for the target element
    action_choice: float = 1.0       # LLM certainty about which action to take
    verification: float = 1.0        # Verifier's certainty that the action succeeded

    @property
    def overall(self) -> float:
        """Minimum of all three — only as strong as the weakest link."""
        return min(self.element_detection, self.action_choice, self.verification)

    @property
    def needs_vision_escalation(self) -> bool:
        """Should we skip Tier-1 and go straight to vision model?"""
        return self.action_choice < THRESHOLD_FORCE_VISION

    @property
    def needs_dom_fallback(self) -> bool:
        """Should we use Playwright DOM click instead of PyAutoGUI pixel click?"""
        return self.element_detection < THRESHOLD_DOM_FALLBACK

    @property
    def needs_human_confirmation(self) -> bool:
        """Stop and ask the user — we have no idea what to do."""
        return self.overall < THRESHOLD_ASK_HUMAN

    def summary(self) -> str:
        return (
            f"elem={self.element_detection:.2f} "
            f"action={self.action_choice:.2f} "
            f"verify={self.verification:.2f} "
            f"overall={self.overall:.2f}"
        )
