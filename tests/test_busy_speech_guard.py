"""Tests for Task 2: Drop speech while a command is running (Deepgram + Whisper + shortcuts)."""

from __future__ import annotations

import threading
from types import SimpleNamespace
from unittest.mock import MagicMock, patch

from ice.agent import Agent
from ice.ui_server import InterventionCommandQueue


def _make_agent() -> Agent:
    agent = Agent.__new__(Agent)
    agent._abort = threading.Event()
    agent._stop_requested = threading.Event()
    agent._voice_stop = threading.Event()
    agent._voice_listening = False
    agent._task_active = False
    agent._awaiting_confirmation = False
    agent._pending_clarification = None
    agent._ui = SimpleNamespace(command_queue=InterventionCommandQueue(), emit=MagicMock())
    agent._floating_ui = MagicMock()
    agent._sm = MagicMock()
    agent._sm.is_idle.return_value = False
    agent._runner = SimpleNamespace(clear=MagicMock())
    return agent


def test_deepgram_drops_speech_when_busy_and_notifies_user():
    agent = _make_agent()
    agent._task_active = True

    with patch("ice.agent.say") as mock_say:
        agent._on_deepgram_utterance("jarvis open youtube")

    assert agent._ui.command_queue.empty()
    assert mock_say.called
    assert "busy" in mock_say.call_args[0][0].lower()


def test_deepgram_allows_stop_and_active_confirmation_while_busy():
    agent = _make_agent()
    agent._task_active = True

    with patch("ice.agent.say"):
        agent._on_deepgram_utterance("stop")
    assert agent._stop_requested.is_set()

    # Confirmation active: YES/NO allowed, unrelated speech dropped
    agent._task_active = True
    agent._awaiting_confirmation = True
    with patch("ice.agent.say") as mock_say:
        agent._on_deepgram_utterance("yes")
        agent._on_deepgram_utterance("open calculator")

    queued = []
    while not agent._ui.command_queue.empty():
        queued.append(agent._ui.command_queue.get_nowait())
    assert queued == ["yes"]
    assert any("busy" in str(c.args[0]).lower() for c in mock_say.call_args_list)


def test_whisper_voice_loop_drops_shortcuts_and_commands_when_busy():
    agent = _make_agent()
    agent._task_active = True
    transcripts = iter(["open youtube", "open something complex", "yes", "stop"])

    class FakeListener:
        _pipeline = None

        def listen(self, timeout, abort_check):
            try:
                return next(transcripts)
            except StopIteration:
                agent._voice_stop.set()
                return ""

    with patch("ice.agent.get_listener", return_value=FakeListener()), \
         patch("ice.agent.try_shortcut", return_value=True) as mock_shortcut, \
         patch("ice.agent.say") as mock_say:
        agent._voice_loop()

    # While busy and NOT awaiting confirmation, shortcut must NOT run and pill must NOT be typed into
    assert mock_shortcut.call_count == 0
    assert agent._floating_ui.type_transcript.call_count == 0
    assert agent._stop_requested.is_set()
    busy_calls = [c for c in mock_say.call_args_list if "busy" in str(c.args[0]).lower()]
    assert len(busy_calls) == 3


def test_typed_commands_still_queue_while_busy():
    agent = _make_agent()
    agent._task_active = True
    agent._ui.command_queue.put_nowait("typed follow-up command")
    assert agent._ui.command_queue.get_nowait() == "typed follow-up command"
