"""Tests for explicit shortcut risk levels and action-type protection with REAL SafetyGate."""

from __future__ import annotations

import threading
from types import SimpleNamespace
from unittest.mock import MagicMock, patch

import pytest

from ice.agent import Agent
from ice.kernel.models import ActionOrigin, KernelAction, RiskTier
from ice.kernel.safety import SafetyGate
from ice.shortcuts import SHORTCUT_RISK_MAP, _SHORTCUT_MAP, match_shortcut
from ice.ui_server import InterventionCommandQueue


def _make_agent(confirm_return: bool) -> tuple[Agent, list[str]]:
    asked: list[str] = []
    agent = Agent.__new__(Agent)
    agent._abort = threading.Event()
    agent._stop_requested = threading.Event()
    agent._voice_stop = threading.Event()
    agent._task_active = False
    agent._awaiting_confirmation = False
    agent._ui = SimpleNamespace(command_queue=InterventionCommandQueue(), emit=MagicMock())
    agent._floating_ui = MagicMock()

    def fake_confirm(action_key: str, question: str) -> bool:
        asked.append(question)
        return confirm_return

    agent._confirm_action = fake_confirm
    return agent, asked


def test_every_shortcut_has_explicit_risk_level():
    descs = {desc for _, _, desc in _SHORTCUT_MAP}
    assert set(SHORTCUT_RISK_MAP.keys()) == descs
    for desc, risk in SHORTCUT_RISK_MAP.items():
        assert isinstance(risk, RiskTier), f"{desc!r} missing RiskTier"
        if desc.lower().startswith("close "):
            assert risk == RiskTier.DESTRUCTIVE, f"{desc!r} must be DESTRUCTIVE"


@pytest.mark.parametrize("cmd", ["keep all tabs except youtube", "keep other tabs"])
def test_close_other_tabs_aliases_require_confirm_via_matched_shortcut(cmd):
    matched = match_shortcut(cmd)
    assert matched is not None
    desc, risk = matched
    assert desc == "Close all other tabs"
    assert risk == RiskTier.DESTRUCTIVE

    agent_deny, asked_deny = _make_agent(confirm_return=False)
    with patch("ice.kernel.safety.get_safety_gate", return_value=SafetyGate()), \
         patch("ice.agent.say"):
        assert agent_deny._gate_action(cmd, "shortcut", {"command": cmd, "shortcut_name": desc, "shortcut_risk": risk.name}) is False
    assert len(asked_deny) == 1

    agent_ok, asked_ok = _make_agent(confirm_return=True)
    with patch("ice.kernel.safety.get_safety_gate", return_value=SafetyGate()), \
         patch("ice.agent.say"):
        assert agent_ok._gate_action(cmd, "shortcut", {"command": cmd, "shortcut_name": desc, "shortcut_risk": risk.name}) is True
    assert len(asked_ok) == 1


@pytest.mark.parametrize(
    "cmd,action_type,params",
    [
        ("how do i install python", "search_web", {"query": "how do i install python"}),
        ("shops close to me", "search_web", {"query": "shops close to me"}),
        ("open Send Anywhere", "open_app", {"app": "Send Anywhere"}),
        ("how do i install python", "shortcut", {"command": "how do i install python"}),
        ("shops close to me", "shortcut", {"command": "shops close to me"}),
        ("open Send Anywhere", "shortcut", {"command": "open Send Anywhere"}),
    ],
)
def test_harmless_phrases_with_install_close_send_do_not_confirm(cmd, action_type, params):
    agent, asked = _make_agent(confirm_return=False)
    with patch("ice.kernel.safety.get_safety_gate", return_value=SafetyGate()), \
         patch("ice.agent.say"):
        assert agent._gate_action(cmd, action_type, params) is True
    assert asked == []


@pytest.mark.parametrize(
    "action_type",
    [
        "close_window", "close_tab", "close_all_windows", "close_browser",
        "delete_file", "install_app", "install_package",
        "shutdown", "power_off", "restart", "reboot",
    ],
)
def test_real_destructive_action_types_always_require_confirm(action_type):
    gate = SafetyGate()
    act = KernelAction(action_type=action_type, params={}, origin=ActionOrigin.USER)
    verdict = gate.evaluate(act, transcript="", screen_text="")
    assert verdict.allow is False
    assert verdict.needs_confirm is True
    assert verdict.risk == RiskTier.DESTRUCTIVE


def test_real_send_actions_require_local_confirmation_without_gemini():
    for send_type in ("whatsapp_send_message", "whatsapp_send_media", "send_email", "send_file"):
        agent_deny, asked_deny = _make_agent(confirm_return=False)
        with patch("ice.kernel.safety.get_safety_gate", return_value=SafetyGate()), \
             patch("httpx.post") as mock_post, \
             patch("ice.agent.say"):
            assert agent_deny._gate_action("send it", send_type, {"contact": "Alice", "message": "hi"}) is False
        assert mock_post.called is False
        assert len(asked_deny) == 1
