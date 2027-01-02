"""Tests for voice shortcut gating using the REAL SafetyGate classifier (no mocks)."""

from __future__ import annotations

import threading
from types import SimpleNamespace
from unittest.mock import MagicMock, patch

import pytest

from ice.agent import Agent
from ice.kernel.models import ActionOrigin, KernelAction, RiskTier
from ice.kernel.safety import SafetyGate
from ice.shortcuts import _SHORTCUT_MAP
from ice.ui_server import InterventionCommandQueue


_REQUIRE_CONFIRM_TERMS = (
    "close", "delete", "remove", "send", "install",
    "shutdown", "power off", "poweroff", "restart", "reboot",
)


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


def test_every_shortcut_closing_deleting_sending_installing_or_powering_off_requires_confirm():
    risky_checked = 0
    for _pat, _fn, desc in _SHORTCUT_MAP:
        low = desc.lower()
        if any(term in low for term in _REQUIRE_CONFIRM_TERMS):
            risky_checked += 1
            # Fresh REAL SafetyGate per shortcut (avoids rate limiter cooldown across rapid loop)
            gate = SafetyGate()
            action = KernelAction(
                action_type="shortcut",
                params={"command": desc},
                thought=desc,
                origin=ActionOrigin.USER,
            )
            verdict = gate.evaluate(action, transcript=desc, screen_text="")
            assert verdict.allow is False, f"{desc!r} was allowed without confirmation"
            assert verdict.needs_confirm is True, f"{desc!r} did not request confirmation"
            assert verdict.risk == RiskTier.DESTRUCTIVE, f"{desc!r} had risk {verdict.risk}"
    assert risky_checked >= 5


@pytest.mark.parametrize(
    "cmd",
    [
        "close window",
        "close tab",
        "close all other tabs",
        "close chrome",
        "close browser",
        "delete file",
        "send message",
        "install update",
        "power off pc",
        "shutdown computer",
    ],
)
def test_real_gate_blocks_when_denied_and_allows_when_confirmed(cmd):
    agent_deny, asked_deny = _make_agent(confirm_return=False)
    with patch("ice.kernel.safety.get_safety_gate", return_value=SafetyGate()), \
         patch("ice.agent.say"):
        assert agent_deny._gate_action(cmd, "shortcut", {"command": cmd}) is False
    assert len(asked_deny) == 1

    agent_ok, asked_ok = _make_agent(confirm_return=True)
    with patch("ice.kernel.safety.get_safety_gate", return_value=SafetyGate()), \
         patch("ice.agent.say"):
        assert agent_ok._gate_action(cmd, "shortcut", {"command": cmd}) is True
    assert len(asked_ok) == 1


@pytest.mark.parametrize("cmd", ["open youtube", "minimize", "maximize", "copy", "refresh", "zoom in"])
def test_safe_shortcuts_do_not_prompt_confirmation(cmd):
    agent, asked = _make_agent(confirm_return=False)
    with patch("ice.kernel.safety.get_safety_gate", return_value=SafetyGate()), \
         patch("ice.agent.say"):
        assert agent._gate_action(cmd, "shortcut", {"command": cmd}) is True
    assert asked == []
