import pytest
from unittest.mock import patch, MagicMock
from ice.agents.verifier_agent import VerifierAgent, VerificationResult
from ice.agents.reasoning_agent import ActionDecision
from ice.world_model import WorldState
import ice.verifier as verifier_mod

def test_verifier_fail_closed():
    # If VLM errors out, it should return False
    with patch("ice.verifier._call_verifier_vlm", side_effect=Exception("API Error")):
        result = verifier_mod.verify_action(None, {"expect_visual": "Button green"}, {})
        assert result == False

def test_verifier_agent_skips_safe_actions():
    agent = VerifierAgent()
    decision = ActionDecision(action="wait", params={"seconds": 1}, thought="waiting", confidence=1.0)
    
    # Should skip and return success immediately
    result = agent.verify(decision, {}, WorldState())
    assert result.success == True
    assert result.reason == "Verification skipped (safe action)"
    
def test_verifier_agent_does_not_skip_risky():
    agent = VerifierAgent()
    decision = ActionDecision(action="open_url", params={"url": "test.com"}, thought="open", confidence=1.0)
    
    # Should NOT skip open_url, should try to verify
    with patch("ice.verifier.verify_action", return_value=False):
        with patch("time.sleep"):
            with patch("ice.capture.grab"):
                result = agent.verify(decision, {}, WorldState())
                assert result.success == False
