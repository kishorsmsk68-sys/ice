"""
tests/test_recovery_manager_branches.py
───────────────────────────────────────
Unit tests for RecoveryManager failure classification, dynamic recovery branches,
and Act clipboard preservation & execution compatibility.
"""

from unittest.mock import MagicMock, patch
import pytest

from ice.kernel.models import (
    KernelAction,
    StateSnapshot,
    VerificationResult,
    VerificationStatus,
    VerificationTier,
)
from ice.kernel.recovery_manager import FailureClass, RecoveryManager
from ice import act


@pytest.fixture
def recovery_mgr():
    return RecoveryManager()


@pytest.fixture
def default_snapshot():
    return StateSnapshot(
        task_id="test_task",
        active_window={"title": "Notepad - Test", "handle": 1234},
        repeated_action_count=0,
        failure_streak=0,
    )


@pytest.fixture
def dummy_action():
    return KernelAction(action_type="click", params={"x": 100, "y": 200})


# ── Failure Classification Tests ───────────────────────────────────────────

def test_classify_failure_stall_repeated_actions(recovery_mgr, default_snapshot, dummy_action):
    default_snapshot.repeated_action_count = 3
    verification = VerificationResult(status=VerificationStatus.FAIL, tier=VerificationTier.TIER_0_IMPLICIT, confidence=1.0)
    assert recovery_mgr.classify_failure(dummy_action, verification, default_snapshot) == FailureClass.STALL_DETECTED


def test_classify_failure_stall_streak(recovery_mgr, default_snapshot, dummy_action):
    default_snapshot.failure_streak = 3
    verification = VerificationResult(status=VerificationStatus.FAIL, tier=VerificationTier.TIER_0_IMPLICIT, confidence=1.0)
    assert recovery_mgr.classify_failure(dummy_action, verification, default_snapshot) == FailureClass.STALL_DETECTED


def test_classify_failure_unknown_state(recovery_mgr, default_snapshot, dummy_action):
    verification = VerificationResult(status=VerificationStatus.UNKNOWN, tier=VerificationTier.TIER_1_STRUCTURED, confidence=0.0)
    assert recovery_mgr.classify_failure(dummy_action, verification, default_snapshot) == FailureClass.UNKNOWN_STATE


def test_classify_failure_element_not_found(recovery_mgr, default_snapshot, dummy_action):
    verification = VerificationResult(
        status=VerificationStatus.FAIL,
        tier=VerificationTier.TIER_1_STRUCTURED,
        confidence=0.0,
        reason="Target button not found on screen",
    )
    assert recovery_mgr.classify_failure(dummy_action, verification, default_snapshot) == FailureClass.ELEMENT_NOT_FOUND


@pytest.mark.parametrize("network_term", [
    "network connection lost",
    "socket closed by remote host",
    "dns resolution failed",
    "host unreachable",
    "disconnected from server",
    "offline mode active",
    "http request error 503",
])
def test_classify_failure_network_keywords(recovery_mgr, default_snapshot, dummy_action, network_term):
    verification = VerificationResult(
        status=VerificationStatus.FAIL,
        tier=VerificationTier.TIER_1_STRUCTURED,
        confidence=0.0,
        reason=f"Failed due to: {network_term}",
    )
    assert recovery_mgr.classify_failure(dummy_action, verification, default_snapshot) == FailureClass.NETWORK_FAILURE


@pytest.mark.parametrize("timeout_term", [
    "operation timed out after 30s",
    "timeout waiting for response",
    "deadline exceeded during processing",
])
def test_classify_failure_timeout_keywords(recovery_mgr, default_snapshot, dummy_action, timeout_term):
    verification = VerificationResult(
        status=VerificationStatus.FAIL,
        tier=VerificationTier.TIER_1_STRUCTURED,
        confidence=0.0,
        reason=f"Error: {timeout_term}",
    )
    assert recovery_mgr.classify_failure(dummy_action, verification, default_snapshot) == FailureClass.TIMEOUT


@pytest.mark.parametrize("perm_term", [
    "permission denied",
    "access forbidden",
    "unauthorized user",
    "privileged operation requires elevation",
    "uac prompt required",
    "admin rights required",
])
def test_classify_failure_permission_keywords(recovery_mgr, default_snapshot, dummy_action, perm_term):
    verification = VerificationResult(
        status=VerificationStatus.FAIL,
        tier=VerificationTier.TIER_1_STRUCTURED,
        confidence=0.0,
        reason=f"Error: {perm_term}",
    )
    assert recovery_mgr.classify_failure(dummy_action, verification, default_snapshot) == FailureClass.PERMISSION_DENIED


@pytest.mark.parametrize("tool_term", [
    "tool failure in scanner",
    "driver crash detected",
    "subsystem error occurred",
    "exception in tool runner",
    "tool error 0x800",
])
def test_classify_failure_tool_keywords(recovery_mgr, default_snapshot, dummy_action, tool_term):
    verification = VerificationResult(
        status=VerificationStatus.FAIL,
        tier=VerificationTier.TIER_1_STRUCTURED,
        confidence=0.0,
        reason=f"Abort: {tool_term}",
    )
    assert recovery_mgr.classify_failure(dummy_action, verification, default_snapshot) == FailureClass.TOOL_FAILURE


@pytest.mark.parametrize("crash_term", [
    "app crash while clicking",
    "process stopped working",
    "process died unexpectedly",
    "window closed without warning",
])
def test_classify_failure_app_crash_keywords(recovery_mgr, default_snapshot, dummy_action, crash_term):
    verification = VerificationResult(
        status=VerificationStatus.FAIL,
        tier=VerificationTier.TIER_1_STRUCTURED,
        confidence=0.0,
        reason=f"Failure: {crash_term}",
    )
    assert recovery_mgr.classify_failure(dummy_action, verification, default_snapshot) == FailureClass.APPLICATION_CRASHED


def test_classify_failure_state_divergence(recovery_mgr, default_snapshot, dummy_action):
    default_snapshot.active_window = {"title": "", "handle": 0}
    verification = VerificationResult(
        status=VerificationStatus.FAIL,
        tier=VerificationTier.TIER_1_STRUCTURED,
        confidence=0.0,
        reason="Window lost",
    )
    assert recovery_mgr.classify_failure(dummy_action, verification, default_snapshot) == FailureClass.STATE_DIVERGENCE


def test_classify_failure_default_action_failure(recovery_mgr, default_snapshot, dummy_action):
    verification = VerificationResult(
        status=VerificationStatus.FAIL,
        tier=VerificationTier.TIER_1_STRUCTURED,
        confidence=0.0,
        reason="generic click did not produce expected effect",
    )
    assert recovery_mgr.classify_failure(dummy_action, verification, default_snapshot) == FailureClass.ACTION_FAILURE


# ── Recovery Plan Branch Tests ─────────────────────────────────────────────

def test_plan_recovery_network_failure_initial(recovery_mgr, default_snapshot, dummy_action):
    default_snapshot.failure_streak = 0
    action_type, params = recovery_mgr.plan_recovery(FailureClass.NETWORK_FAILURE, dummy_action, default_snapshot)
    assert action_type == "wait"
    assert params.get("duration") == 2.0 or params.get("seconds") == 2.0
    assert "network" in params.get("thought", "").lower()


def test_plan_recovery_network_failure_escalated(recovery_mgr, default_snapshot, dummy_action):
    default_snapshot.failure_streak = 2
    action_type, params = recovery_mgr.plan_recovery(FailureClass.NETWORK_FAILURE, dummy_action, default_snapshot)
    assert action_type == "speak"
    assert "internet" in params.get("text", "").lower() or "connection" in params.get("text", "").lower()


def test_plan_recovery_permission_denied(recovery_mgr, default_snapshot, dummy_action):
    action_type, params = recovery_mgr.plan_recovery(FailureClass.PERMISSION_DENIED, dummy_action, default_snapshot)
    assert action_type == "speak"
    assert "permission" in params.get("text", "").lower() or "administrator" in params.get("text", "").lower()


def test_plan_recovery_timeout_initial(recovery_mgr, default_snapshot, dummy_action):
    default_snapshot.failure_streak = 1
    action_type, params = recovery_mgr.plan_recovery(FailureClass.TIMEOUT, dummy_action, default_snapshot)
    assert action_type == "wait"
    assert params.get("duration") == 2.0 or params.get("seconds") == 2.0


def test_plan_recovery_timeout_escalated(recovery_mgr, default_snapshot, dummy_action):
    default_snapshot.failure_streak = 3
    action_type, params = recovery_mgr.plan_recovery(FailureClass.TIMEOUT, dummy_action, default_snapshot)
    assert action_type == "speak"
    assert "timed out" in params.get("text", "").lower()


def test_plan_recovery_tool_failure_initial(recovery_mgr, default_snapshot):
    action = KernelAction(action_type="run_blender_script", params={})
    default_snapshot.failure_streak = 1
    action_type, params = recovery_mgr.plan_recovery(FailureClass.TOOL_FAILURE, action, default_snapshot)
    assert action_type == "hotkey"
    assert params.get("keys") == ["escape"]


def test_plan_recovery_tool_failure_escalated(recovery_mgr, default_snapshot):
    action = KernelAction(action_type="run_blender_script", params={})
    default_snapshot.failure_streak = 2
    action_type, params = recovery_mgr.plan_recovery(FailureClass.TOOL_FAILURE, action, default_snapshot)
    assert action_type == "speak"
    assert "run_blender_script" in params.get("text", "")


def test_plan_recovery_goal_blocked(recovery_mgr, default_snapshot, dummy_action):
    action_type, params = recovery_mgr.plan_recovery(FailureClass.GOAL_BLOCKED, dummy_action, default_snapshot)
    assert action_type == "speak"
    assert "blocked" in params.get("text", "").lower() or "assist" in params.get("text", "").lower()


def test_plan_recovery_stall_detected_escalation(recovery_mgr, default_snapshot, dummy_action):
    default_snapshot.repeated_action_count = 1
    # First time -> hotkey escape
    action_type, params = recovery_mgr.plan_recovery(FailureClass.STALL_DETECTED, dummy_action, default_snapshot)
    assert action_type == "hotkey"
    assert params.get("keys") == ["escape"]

    # Repeated escalation (> 2) -> speak
    recovery_mgr.plan_recovery(FailureClass.STALL_DETECTED, dummy_action, default_snapshot)
    action_type, params = recovery_mgr.plan_recovery(FailureClass.STALL_DETECTED, dummy_action, default_snapshot)
    assert action_type == "speak"


def test_plan_recovery_element_not_found(recovery_mgr, default_snapshot, dummy_action):
    action_type, params = recovery_mgr.plan_recovery(FailureClass.ELEMENT_NOT_FOUND, dummy_action, default_snapshot)
    assert action_type == "scroll"
    assert params.get("direction") == "down"


def test_plan_recovery_application_crashed(recovery_mgr, default_snapshot):
    action = KernelAction(action_type="click", params={"app": "Chrome"})
    action_type, params = recovery_mgr.plan_recovery(FailureClass.APPLICATION_CRASHED, action, default_snapshot)
    assert action_type == "launch_app"
    assert params.get("app") == "Chrome"


def test_plan_recovery_state_divergence(recovery_mgr, default_snapshot, dummy_action):
    action_type, params = recovery_mgr.plan_recovery(FailureClass.STATE_DIVERGENCE, dummy_action, default_snapshot)
    assert action_type == "re_observe"


def test_plan_recovery_unknown_state(recovery_mgr, default_snapshot, dummy_action):
    action_type, params = recovery_mgr.plan_recovery(FailureClass.UNKNOWN_STATE, dummy_action, default_snapshot)
    assert action_type == "wait"
    assert params.get("duration") == 1.0 or params.get("seconds") == 1.0


# ── Act Type & Clipboard Preservation Tests ─────────────────────────────────

def test_act_type_preserves_and_restores_user_clipboard():
    initial_user_clipboard = "Sensitive User Clipboard Data #9988"
    typed_content = "Hello from ICE agent automation!"

    clipboard_state = {"current": initial_user_clipboard}

    def fake_paste():
        return clipboard_state["current"]

    def fake_copy(val):
        clipboard_state["current"] = val

    with patch("pyperclip.paste", side_effect=fake_paste), \
         patch("pyperclip.copy", side_effect=fake_copy), \
         patch("pyautogui.hotkey") as mock_hotkey:

        success = act._type({"text": typed_content})
        assert success is True
        mock_hotkey.assert_called_with("ctrl", "v")
        # Ensure user's previous clipboard was restored
        assert clipboard_state["current"] == initial_user_clipboard


def test_act_type_handles_pyperclip_failure_with_write_fallback():
    with patch("pyperclip.paste", side_effect=Exception("Clipboard unavailable")), \
         patch("pyautogui.write") as mock_write:

        success = act._type({"text": "fallback text typing"})
        assert success is True
        mock_write.assert_called_with("fallback text typing", interval=0.03)


def test_act_wait_duration_and_seconds_compatibility():
    with patch("time.sleep") as mock_sleep:
        assert act._wait({"duration": 0.5}) is True
        mock_sleep.assert_called_with(0.5)

    with patch("time.sleep") as mock_sleep:
        assert act._wait({"seconds": 1.5}) is True
        mock_sleep.assert_called_with(1.5)


def test_act_launch_app_alias_execution():
    with patch("ice.act._open_app", return_value=True) as mock_open:
        success = act.execute({"action": "launch_app", "params": {"app": "notepad"}})
        assert success is True
        mock_open.assert_called_once()
