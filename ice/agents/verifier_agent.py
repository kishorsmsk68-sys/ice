"""
ice/agents/verifier_agent.py
────────────────────────────
Specialist Verifier Agent.

Responsibilities:
  - Captures post-action screenshot
  - Runs OCR fast-path (cheap) then VLM fallback (expensive) to verify success
  - Calls Self-Critic (Phase 6) for a second opinion after verification
  - Returns VerificationResult with success flag, reason, and confidence
  - Updates WorldState
"""

from __future__ import annotations

import time
from dataclasses import dataclass

from loguru import logger
from PIL import Image

import ice.capture as capture
import ice.verifier as verifier_mod
from ice.agents.reasoning_agent import ActionDecision
from ice.world_model import WorldState


@dataclass
class VerificationResult:
    """Result of the Verifier + Critic combined check."""
    success: bool
    reason: str
    confidence: float
    critic_approved: bool = True    # Set to False if Self-Critic disagrees
    critic_suggestion: str = ""     # Better action suggested by Critic


class VerifierAgent:
    """
    Wraps verifier.py and adds Self-Critic post-check (Phase 6).
    """

    def verify(
        self,
        decision: ActionDecision,
        step_data: dict,
        world_state: WorldState,
        settle_time: float = 1.0,
        tool_used: str = "pyautogui",
    ) -> VerificationResult:
        """
        Verify whether the action succeeded.

        Args:
            decision:     The ActionDecision that was executed
            step_data:    The planner step with expect_ocr / expect_visual
            world_state:  Current shared world state
            settle_time:  Seconds to wait for screen to settle before capture
            tool_used:    The tool that executed the action (e.g. 'whatsapp_uia')

        Returns:
            VerificationResult(success, reason, confidence, critic_approved)
        """
        # Skip verification for side-effect-free or declarative actions
        skip_actions = {"speak", "wait", "done"}
        if decision.action in skip_actions:
            return VerificationResult(success=True, reason="Verification skipped (safe action)", confidence=1.0)
        if decision.action == "mcp_call":
            success = world_state.last_action_success is True
            return VerificationResult(
                success=success,
                reason="Verified from MCP service result" if success else "MCP service call failed",
                confidence=1.0 if success else 0.0,
            )

        # Let the screen settle
        time.sleep(settle_time)

        # Capture post-action screenshot
        verify_screenshot = capture.grab(label="verify")

        # Explicit OS-backed evidence cannot be overruled by a plausible image.
        from ice.postconditions import check_postconditions
        postcondition = check_postconditions(step_data)
        if not postcondition.success:
            logger.warning(f"[VerifierAgent] {postcondition.reason}")
            return VerificationResult(success=False, reason=postcondition.reason, confidence=0.0)

        # Run semantic verifier (OCR fast-path → VLM fallback)
        if postcondition.applicable:
            verify_ok = True
            reason = postcondition.reason
            v_confidence = 1.0
        else:
            try:
                verify_ok = verifier_mod.verify_action(verify_screenshot, step_data, decision.to_act_dict())
                reason = "Verified via OCR/VLM"
                v_confidence = 0.90 if verify_ok else 0.20
            except Exception as e:
                logger.error(f"[VerifierAgent] Verification error: {e}")
                verify_ok = False
                reason = f"Verification error: {e}"
                v_confidence = 0.0

        # ── Multi-Modal Confidence Matrix ─────────────────────────────────────
        # Phase 1.3: Combine OCR, VLM, and action history signals into a
        # weighted confidence score rather than a binary success flag.
        # This implements granular uncertainty estimation (Section 4.9).
        #
        # ocr_confidence:     1.0 if expected OCR text found in screen, else 0.0
        # vlm_confidence:     0.9 if VLM agreed, 0.2 if it disagreed, 0.0 on error
        # history_confidence: penalise if this same action failed recently

        # OCR Signal
        expect_ocr = step_data.get("expect_ocr", "").lower().strip()
        try:
            import ice.ocr as ocr_mod
            if hasattr(ocr_mod, "extract_text"):
                ocr_text = ocr_mod.extract_text(verify_screenshot).lower()
            elif hasattr(ocr_mod, "run"):
                ocr_text = ocr_mod.run(verify_screenshot).lower()
            else:
                ocr_text = world_state.last_ocr_text.lower()
        except Exception:
            ocr_text = world_state.last_ocr_text.lower()
        ocr_confidence = 1.0 if (expect_ocr and expect_ocr in ocr_text) else (0.5 if not expect_ocr else 0.0)

        # VLM Signal
        vlm_confidence = v_confidence

        # History Signal: penalise if the last N steps all failed
        recent = world_state.failed_steps[-3:]
        history_confidence = max(0.3, 1.0 - (len(recent) * 0.15))

        # Weighted composite: OCR 30%, VLM 50%, history 20%
        composite_confidence = (0.30 * ocr_confidence) + (0.50 * vlm_confidence) + (0.20 * history_confidence)
        composite_confidence = round(max(0.0, min(1.0, composite_confidence)), 3)

        # Persist to WorldState so orchestrator can react
        world_state.confidence_last_action = composite_confidence
        world_state.confidence_matrix = {
            "ocr": ocr_confidence,
            "vlm": vlm_confidence,
            "history": history_confidence,
            "composite": composite_confidence,
        }

        # Low-confidence guard: if critically uncertain, mark as failed so recovery fires
        from ice.world_model import CONFIDENCE_ASK_HUMAN
        if composite_confidence < CONFIDENCE_ASK_HUMAN:
            logger.warning(
                f"[VerifierAgent] Confidence {composite_confidence:.2f} below HITL threshold "
                f"({CONFIDENCE_ASK_HUMAN}). Marking step as uncertain."
            )
            verify_ok = False

        result = VerificationResult(
            success=verify_ok,
            reason=reason,
            confidence=composite_confidence,
        )
        if decision.action == "shortcut" and result.success:
            return result
        native_context = " ".join(
            (world_state.current_goal, str(step_data.get("action", "")), decision.thought)
        ).lower()
        if "whatsapp" in native_context and result.success:
            # The native WhatsApp adapter uses semantic keyboard workflows.
            # A generic screenshot critic can mistake search typing for an
            # incomplete action and trigger stale recovery retries.
            return result

        # ── Phase 6: Self-Critic ──────────────────────────────────────────────
        # Skip critic when a native UIA/DOM tool already gave us ground-truth.
        # These tools read the accessibility tree directly — they cannot lie.
        _GROUND_TRUTH_TOOLS = {"whatsapp_uia", "playwright", "uia"}
        if verify_ok and tool_used in _GROUND_TRUTH_TOOLS:
            logger.debug(f"[VerifierAgent] Skipping Self-Critic: ground-truth tool '{tool_used}' confirmed success.")
            return result

        if verify_ok:
            result = self._run_critic(result, decision, step_data, world_state)

        return result

    def _run_critic(
        self,
        result: VerificationResult,
        decision: ActionDecision,
        step_data: dict,
        world_state: WorldState,
    ) -> VerificationResult:
        """
        Self-Critic pass: was this the RIGHT action, not just a successful one?
        Only runs when verifier says success, to catch planning errors.
        """
        try:
            from ice.critic import critique
            critique_result = critique(world_state, decision, step_data, result)
            if not critique_result.correct:
                logger.warning(
                    f"[VerifierAgent] Self-Critic disagrees: {critique_result.reasoning}. "
                    f"Suggested: {critique_result.better_action}"
                )
                result.critic_approved = False
                result.critic_suggestion = critique_result.better_action or ""
                # Don't mark as failed — Critic is advisory. Recovery handles escalation.
        except ImportError:
            pass  # critic.py not yet built — skip silently
        except Exception as e:
            logger.debug(f"[VerifierAgent] Critic error (non-fatal): {e}")

        return result
