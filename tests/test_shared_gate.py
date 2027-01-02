"""Tests for Task 5a: shared authorize_action gate + Executive migration."""

from __future__ import annotations

from unittest.mock import MagicMock, patch

from ice.kernel.models import ActionOrigin, KernelAction, RiskTier, SafetyVerdict
from ice.kernel.safety import authorize_action


def _allow_verdict() -> SafetyVerdict:
    return SafetyVerdict(
        allow=True, needs_confirm=False, reason="ok", risk=RiskTier.REVERSIBLE, origin=ActionOrigin.USER
    )


def test_stop_cancel_abort_are_ungated():
    for act_name in ("stop", "cancel", "abort"):
        act = KernelAction(action_type=act_name, params={})
        with patch("ice.kernel.safety.get_safety_gate") as mock_gate, \
             patch("ice.kernel.router.get_router") as mock_router:
            allowed, verdict = authorize_action("stop", act)
        assert allowed is True
        assert verdict.allow is True
        assert mock_gate.called is False
        assert mock_router.called is False


def test_authorize_action_approve_deny_and_error():
    fake_router = MagicMock()

    # 1. Approve (second opinion returns True) -> allowed without prompting user
    fake_router.get_second_opinion.return_value = True
    confirm_cb = MagicMock(return_value=False)
    act = KernelAction(action_type="click", params={"x": 1, "y": 2})
    with patch("ice.kernel.safety.get_safety_gate") as mock_gate, \
         patch("ice.kernel.router.get_router", return_value=fake_router):
        mock_gate.return_value.evaluate.return_value = _allow_verdict()
        allowed, verdict = authorize_action(
            "click ok", act, needs_second_opinion=True, confirm_cb=confirm_cb
        )
    assert allowed is True
    assert verdict.allow is True
    assert confirm_cb.called is False

    # 2. Deny (second opinion returns False, user denies) -> blocked
    fake_router.get_second_opinion.return_value = False
    confirm_deny = MagicMock(return_value=False)
    act2 = KernelAction(action_type="click", params={"x": 1, "y": 2})
    with patch("ice.kernel.safety.get_safety_gate") as mock_gate, \
         patch("ice.kernel.router.get_router", return_value=fake_router):
        mock_gate.return_value.evaluate.return_value = _allow_verdict()
        allowed, verdict = authorize_action(
            "click ok", act2, needs_second_opinion=True, confirm_cb=confirm_deny
        )
    assert allowed is False
    assert verdict.needs_confirm is True
    assert confirm_deny.call_count == 1

    # 3. Error (second opinion raises, confirm_cb approves -> allowed with _user_approved)
    fake_router.get_second_opinion.side_effect = RuntimeError("timeout")
    confirm_approve = MagicMock(return_value=True)
    act3 = KernelAction(action_type="click", params={"x": 1, "y": 2})
    with patch("ice.kernel.safety.get_safety_gate") as mock_gate, \
         patch("ice.kernel.router.get_router", return_value=fake_router):
        mock_gate.return_value.evaluate.return_value = _allow_verdict()
        allowed, verdict = authorize_action(
            "click ok", act3, needs_second_opinion=True, confirm_cb=confirm_approve
        )
    assert allowed is True
    assert getattr(act3, "_user_approved", False) is True
    assert confirm_approve.call_count == 1

    # 4. confirm_cb itself raises -> fails closed (denied)
    confirm_boom = MagicMock(side_effect=RuntimeError("ui crashed"))
    act4 = KernelAction(action_type="click", params={"x": 1, "y": 2})
    with patch("ice.kernel.safety.get_safety_gate") as mock_gate, \
         patch("ice.kernel.router.get_router", return_value=fake_router):
        mock_gate.return_value.evaluate.return_value = _allow_verdict()
        allowed, verdict = authorize_action(
            "click ok", act4, needs_second_opinion=True, confirm_cb=confirm_boom
        )
    assert allowed is False
    assert verdict.needs_confirm is True
