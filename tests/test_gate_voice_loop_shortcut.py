"""Tests for Task 5b: _voice_loop shortcut gated by shared authorize_action."""

from __future__ import annotations

import threading
from types import SimpleNamespace
from unittest.mock import MagicMock, patch

from ice.agent import Agent
from ice.kernel.models import ActionOrigin, RiskTier, SafetyVerdict
from ice.ui_server import InterventionCommandQueue


def _make_agent() -> Agent:
    agent = Agent.__new__(Agent)
    agent._abort = threading.Event()
    agent._stop_requested = threading.Event()
    agent._voice_stop = threading.Event()
    agent._voice_listening = False
    agent._task_active = False
    agent._awaiting_confirmation = False
    agent._ui = SimpleNamespace(command_queue=InterventionCommandQueue(), emit=MagicMock())
    agent._floating_ui = MagicMock()
    agent._handle_intervention_command = lambda cmd: False
    return agent


def _run_one(command: str):
    calls = {"n": 0}
    agent = _make_agent()

    class FakeListener:
        _pipeline = None

        def listen(self, timeout, abort_check):
            calls["n"] += 1
            if calls["n"] == 1:
                return command
            agent._voice_stop.set()
            return ""

    return agent, FakeListener()


def test_voice_loop_shortcut_approve():
    agent, listener = _run_one("open youtube")
    allow = SafetyVerdict(
        allow=True, needs_confirm=False, reason="ok", risk=RiskTier.SAFE, origin=ActionOrigin.USER
    )
    with patch("ice.agent.get_listener", return_value=listener), \
         patch("ice.kernel.safety.authorize_action", return_value=(True, allow)) as mock_gate, \
         patch("ice.agent.try_shortcut", return_value=True) as mock_sc, \
         patch("ice.agent.say"):
        agent._voice_loop()

    assert mock_gate.call_count == 1
    assert mock_sc.call_count == 1


def test_voice_loop_shortcut_deny():
    agent, listener = _run_one("close window")
    deny = SafetyVerdict(
        allow=False, needs_confirm=True, reason="denied", risk=RiskTier.DESTRUCTIVE, origin=ActionOrigin.USER
    )
    with patch("ice.agent.get_listener", return_value=listener), \
         patch("ice.kernel.safety.authorize_action", return_value=(False, deny)) as mock_gate, \
         patch("ice.agent.try_shortcut", return_value=True) as mock_sc, \
         patch("ice.agent.say") as mock_say:
        agent._voice_loop()

    assert mock_gate.call_count == 1
    assert mock_sc.call_count == 0
    assert agent._floating_ui.type_transcript.call_count == 0
    assert any("denied" in str(c.args[0]).lower() for c in mock_say.call_args_list)


def test_voice_loop_shortcut_gate_error_fails_closed():
    agent, listener = _run_one("open youtube")
    with patch("ice.agent.get_listener", return_value=listener), \
         patch("ice.kernel.safety.authorize_action", side_effect=RuntimeError("gate crash")), \
         patch("ice.agent.try_shortcut", return_value=True) as mock_sc, \
         patch("ice.agent.say") as mock_say:
        agent._voice_loop()

    assert mock_sc.call_count == 0
    assert agent._floating_ui.type_transcript.call_count == 0
    assert any("stopped" in str(c.args[0]).lower() for c in mock_say.call_args_list)
