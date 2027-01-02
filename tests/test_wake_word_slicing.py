"""Tests for wake-word prefix stripping in both Deepgram and local Whisper paths."""

from __future__ import annotations

import threading
from types import SimpleNamespace
from unittest.mock import MagicMock, patch

from ice.agent import Agent
from ice.ui_server import InterventionCommandQueue


def _make_agent() -> Agent:
    agent = Agent.__new__(Agent)
    agent._abort = threading.Event()
    agent._voice_stop = threading.Event()
    agent._voice_listening = False
    agent._task_active = False
    agent._ui = SimpleNamespace(command_queue=InterventionCommandQueue(), emit=MagicMock())
    agent._floating_ui = MagicMock()
    agent._handle_intervention_command = lambda cmd: False
    return agent


def test_deepgram_wake_word_slicing_longest_first_whole_word():
    agent = _make_agent()

    agent._on_deepgram_utterance("jarvis first command")
    assert agent._ui.command_queue.get_nowait() == "first command"

    agent._on_deepgram_utterance("open youtube")
    assert agent._ui.command_queue.get_nowait() == "open youtube"

    agent._on_deepgram_utterance("jarvision first command")
    assert agent._ui.command_queue.get_nowait() == "jarvision first command"

    agent._on_deepgram_utterance("jarvisai, check status")
    assert agent._ui.command_queue.get_nowait() == "check status"

    agent._on_deepgram_utterance("jarvis")
    assert agent._ui.command_queue.empty()


def test_voice_loop_wake_word_slicing_longest_first_whole_word():
    agent = _make_agent()
    transcripts = iter(["jarvis first command", "open youtube", "jarvision test"])

    class FakeListener:
        _pipeline = None

        def listen(self, timeout, abort_check):
            try:
                return next(transcripts)
            except StopIteration:
                agent._voice_stop.set()
                return ""

    with patch("ice.agent.get_listener", return_value=FakeListener()), \
         patch("ice.agent.try_shortcut", return_value=False), \
         patch("ice.agent.say"):
        agent._voice_loop()

    seen = [c.args[0] for c in agent._floating_ui.type_transcript.call_args_list]
    assert seen == ["first command", "open youtube", "jarvision test"]
