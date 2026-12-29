"""Tests for Task 3: Wiring get_second_opinion into KernelExecutive."""

from __future__ import annotations

from unittest.mock import MagicMock, patch

from ice.kernel.executive import Executive
from ice.kernel.models import (
    ActionOrigin,
    KernelAction,
    Observation,
    ObservationSource,
    RiskTier,
    SafetyVerdict,
)
from ice.kernel.router import RiskRouter, RoutePlan
from ice.kernel.state_manager import KernelStateManager


def _run_executive_with_second_opinion(
    *,
    gemini_configured: bool,
    second_opinion_return=None,
    second_opinion_exc: Exception | None = None,
    approval_result: bool = False,
):
    exec_kernel = Executive(state_manager=KernelStateManager())
    executed = []
    approvals = []

    def observe_cb():
        return Observation(
            source=ObservationSource.SYSTEM,
            active_window={"title": "TestApp"},
            detected_elements=[],
        )

    def reason_cb(snapshot, goal_prompt):
        return KernelAction(
            action_type="click",
            params={"x": 10, "y": 20},
            thought="retry click",
            bound_state_version=snapshot.version,
            risk_tier=RiskTier.REVERSIBLE,
            origin=ActionOrigin.USER,
        )

    def execute_cb(action, snapshot):
        executed.append(action.action_type)
        return True, {"completed": True}

    def approval_cb(action_type, params, reason):
        approvals.append((action_type, reason))
        return approval_result

    plan = RoutePlan(
        path="D",
        risk=RiskTier.SENSITIVE,
        needs_second_opinion=True,
        estimated_latency_ms=800,
        reason="needs review",
    )
    fake_router = RiskRouter()

    fake_cfg = MagicMock()
    fake_cfg.gemini.is_configured = gemini_configured
    fake_cfg.gemini.model = "gemini-2.5-flash"
    fake_cfg.gemini.api_key = "fake-key"
    fake_cfg.production.task_timeout_s = 30.0

    with patch("ice.kernel.executive.say"), \
         patch("ice.kernel.router.get_router", return_value=fake_router), \
         patch.object(fake_router, "plan_route", return_value=plan), \
         patch("ice.config.cfg", fake_cfg), \
         patch("ice.kernel.safety.get_safety_gate") as mock_gate:
        mock_gate.return_value.evaluate.return_value = SafetyVerdict(
            allow=True, needs_confirm=False, reason="ok", risk=RiskTier.REVERSIBLE, origin=ActionOrigin.USER
        )
        if second_opinion_exc is not None:
            with patch.object(fake_router, "get_second_opinion", side_effect=second_opinion_exc):
                ok = exec_kernel.execute_goal(
                    "click ok",
                    observe_cb=observe_cb,
                    reason_cb=reason_cb,
                    execute_cb=execute_cb,
                    approval_cb=approval_cb,
                )
        elif second_opinion_return is not None:
            mock_resp = MagicMock()
            mock_resp.status_code = second_opinion_return[0]
            mock_resp.json.return_value = second_opinion_return[1]
            with patch("httpx.post", return_value=mock_resp):
                ok = exec_kernel.execute_goal(
                    "click ok",
                    observe_cb=observe_cb,
                    reason_cb=reason_cb,
                    execute_cb=execute_cb,
                    approval_cb=approval_cb,
                )
        else:
            ok = exec_kernel.execute_goal(
                "click ok",
                observe_cb=observe_cb,
                reason_cb=reason_cb,
                execute_cb=execute_cb,
                approval_cb=approval_cb,
            )
    return ok, executed, approvals


def test_second_opinion_approved_executes_without_prompt():
    ok, executed, approvals = _run_executive_with_second_opinion(
        gemini_configured=True,
        second_opinion_return=(200, {"candidates": [{"content": {"parts": [{"text": '{"match": true, "reason": "safe"}'}]}}]}),
        approval_result=False,
    )
    assert ok is True
    assert executed == ["click"]
    assert approvals == []


def test_second_opinion_rejected_requires_confirmation():
    ok_deny, exec_deny, app_deny = _run_executive_with_second_opinion(
        gemini_configured=True,
        second_opinion_return=(200, {"candidates": [{"content": {"parts": [{"text": '{"match": false, "reason": "mismatch"}'}]}}]}),
        approval_result=False,
    )
    assert ok_deny is False
    assert exec_deny == []
    assert len(app_deny) == 1

    ok_allow, exec_allow, app_allow = _run_executive_with_second_opinion(
        gemini_configured=True,
        second_opinion_return=(200, {"candidates": [{"content": {"parts": [{"text": '{"match": false, "reason": "mismatch"}'}]}}]}),
        approval_result=True,
    )
    assert ok_allow is True
    assert exec_allow == ["click"]
    assert len(app_allow) == 1


def test_second_opinion_failure_requires_confirmation():
    ok_deny, exec_deny, app_deny = _run_executive_with_second_opinion(
        gemini_configured=True,
        second_opinion_exc=RuntimeError("network down"),
        approval_result=False,
    )
    assert ok_deny is False
    assert exec_deny == []
    assert len(app_deny) == 1

    ok_http, exec_http, app_http = _run_executive_with_second_opinion(
        gemini_configured=True,
        second_opinion_return=(500, {}),
        approval_result=True,
    )
    assert ok_http is True
    assert exec_http == ["click"]
    assert len(app_http) == 1


def test_second_opinion_gemini_unconfigured_requires_confirmation():
    ok_deny, exec_deny, app_deny = _run_executive_with_second_opinion(
        gemini_configured=False,
        approval_result=False,
    )
    assert ok_deny is False
    assert exec_deny == []
    assert len(app_deny) == 1

    ok_allow, exec_allow, app_allow = _run_executive_with_second_opinion(
        gemini_configured=False,
        approval_result=True,
    )
    assert ok_allow is True
    assert exec_allow == ["click"]
    assert len(app_allow) == 1
