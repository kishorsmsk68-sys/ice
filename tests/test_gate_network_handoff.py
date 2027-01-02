"""Tests for network handoff gating: approve, deny, missing secret, and gate error."""

from __future__ import annotations

import threading
from types import SimpleNamespace
from unittest.mock import MagicMock, patch

from ice.agent import Agent
from ice.kernel.safety import SafetyGate
from ice.ui_server import InterventionCommandQueue


def _run_handoff(
    *,
    shared_secret: str,
    confirm_return: bool = False,
    handoff_return: bool = True,
    gate_exc: Exception | None = None,
):
    agent = Agent.__new__(Agent)
    agent._abort = threading.Event()
    agent._stop_requested = threading.Event()
    agent._voice_stop = threading.Event()
    agent._task_active = False
    agent._awaiting_confirmation = False
    agent._pending_clarification = None
    agent.is_active = True

    agent._ui = SimpleNamespace(
        command_queue=InterventionCommandQueue(),
        emit=MagicMock(),
    )
    agent._ui.has_command = lambda: not agent._ui.command_queue.empty()
    agent._ui.pop_command = lambda: agent._ui.command_queue.get_nowait()

    agent._floating_ui = MagicMock()
    agent._sm = MagicMock()
    agent._sm.is_idle.return_value = True
    agent.world_state = SimpleNamespace(recent_commands=[], last_speech="", current_user="")

    q = ["open notes"]
    agent._runner = SimpleNamespace(_queue=q, clear=lambda: q.clear(), empty=lambda: len(q) == 0)
    agent._node = MagicMock()
    agent._node.shared_secret = shared_secret
    agent._node.request_handoff.return_value = handoff_return
    agent._node.last_error = "target_not_found"
    agent._apply_contextual_clarification = lambda cmd: cmd
    agent._shutdown = lambda: None

    asked: list[str] = []

    def fake_confirm(action_key: str, question: str) -> bool:
        asked.append(question)
        agent._abort.set()
        return confirm_return

    agent._confirm_action = fake_confirm

    def fake_say(msg: str) -> None:
        if "Cannot transfer" in msg or "stopped it" in msg or "Transferred" in msg or "Handoff to" in msg:
            agent._abort.set()

    agent._ui.command_queue.put_nowait("switch to laptop")

    if gate_exc is not None:
        with patch("ice.kernel.safety.authorize_action", side_effect=gate_exc), \
             patch("ice.agent.say", side_effect=fake_say), \
             patch("httpx.post") as mock_post:
            agent.run()
    else:
        with patch("ice.kernel.safety.get_safety_gate", return_value=SafetyGate()), \
             patch("ice.agent.say", side_effect=fake_say), \
             patch("httpx.post") as mock_post:
            agent.run()

    return agent, asked, q, mock_post


def test_network_handoff_approve_sends_and_skips_gemini():
    agent, asked, q, mock_post = _run_handoff(shared_secret="s3cr3t", confirm_return=True)
    assert len(asked) == 1
    assert "laptop" in asked[0]
    assert mock_post.called is False
    agent._node.request_handoff.assert_called_once_with("laptop", ["open notes"])
    assert q == []


def test_network_handoff_deny_blocks_and_preserves_queue():
    agent, asked, q, mock_post = _run_handoff(shared_secret="s3cr3t", confirm_return=False)
    assert len(asked) == 1
    assert mock_post.called is False
    agent._node.request_handoff.assert_not_called()
    assert q == ["open notes"]


def test_network_handoff_missing_secret_denies_without_prompt():
    agent, asked, q, mock_post = _run_handoff(shared_secret="", confirm_return=True)
    assert asked == []
    assert mock_post.called is False
    agent._node.request_handoff.assert_not_called()
    assert q == ["open notes"]


def test_network_handoff_failure_preserves_queue():
    agent, asked, q, mock_post = _run_handoff(
        shared_secret="s3cr3t", confirm_return=True, handoff_return=False
    )
    assert len(asked) == 1
    assert mock_post.called is False
    agent._node.request_handoff.assert_called_once_with("laptop", ["open notes"])
    # Must NOT clear queue when coordinator did not confirm delivery
    assert q == ["open notes"]


def test_network_handoff_gate_error_fails_closed():
    agent, asked, q, mock_post = _run_handoff(
        shared_secret="s3cr3t", confirm_return=True, gate_exc=RuntimeError("gate boom")
    )
    assert mock_post.called is False
    agent._node.request_handoff.assert_not_called()
    assert q == ["open notes"]
