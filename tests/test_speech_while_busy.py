"""Tests confirming speech heard while a command runs is dropped (except stop/cancel/confirm).

Uses mocks only — never controls real apps, sends messages, or touches the microphone.
"""

from __future__ import annotations

import threading
import time
from types import SimpleNamespace
from unittest.mock import MagicMock, patch

from ice.agent import Agent
from ice.ui_server import InterventionCommandQueue


def _make_minimal_agent() -> Agent:
    agent = Agent.__new__(Agent)
    agent._abort = threading.Event()
    agent._stop_requested = threading.Event()
    agent._voice_stop = threading.Event()
    agent._gesture_stop = threading.Event()
    agent._task_active = False
    agent._awaiting_confirmation = False
    agent._pending_clarification = None
    agent._node = None
    agent.is_active = True

    agent._ui = SimpleNamespace(
        command_queue=InterventionCommandQueue(),
        emit=MagicMock(),
    )
    agent._ui.has_command = lambda: not agent._ui.command_queue.empty()
    agent._ui.pop_command = lambda: (
        agent._ui.command_queue.get_nowait() if not agent._ui.command_queue.empty() else None
    )

    agent._floating_ui = MagicMock()
    agent._sm = MagicMock()
    agent._sm.is_idle.return_value = True
    agent._monitor = MagicMock()
    agent.world_state = SimpleNamespace(recent_commands=[], last_speech="", current_user="")
    agent._conv_manager = MagicMock()
    agent._conv_manager.process.side_effect = lambda cmd, world_state=None: {
        "intent": "task",
        "emotion": "neutral",
        "task_action": cmd,
    }

    q: list[str] = []
    agent._runner = SimpleNamespace(
        enqueue=lambda c: q.append(c),
        empty=lambda: len(q) == 0,
        next=lambda: q.pop(0) if q else None,
        clear=lambda: q.clear(),
        _queue=q,
    )
    return agent


def test_deepgram_speech_during_running_command_is_dropped():
    agent = _make_minimal_agent()
    executed: list[str] = []
    first_started = threading.Event()
    release_first = threading.Event()
    first_done = threading.Event()

    def fake_execute_task(cmd: str) -> bool:
        agent._task_active = True
        try:
            executed.append(cmd)
            if cmd == "first command":
                first_started.set()
                release_first.wait(timeout=2.0)
                first_done.set()
                agent._abort.set()
            return True
        finally:
            agent._task_active = False

    agent._execute_task = fake_execute_task
    agent._apply_contextual_clarification = lambda cmd: cmd
    agent._handle_intervention_command = lambda cmd: False
    agent._cancel_fast_path = lambda cmd: False
    agent._camera_object_response = lambda cmd: None
    agent._browser_fast_path = lambda cmd: None
    agent._ui_semantic_fast_path = lambda cmd: None
    agent._shutdown = lambda: None

    with patch("ice.agent.say") as mock_say, \
         patch("ice.butler_tools.try_instant_response", return_value=None):
        agent_thread = threading.Thread(target=agent.run, daemon=True)
        agent_thread.start()

        # Trigger first command via Deepgram callback
        agent._on_deepgram_utterance("first command")
        assert first_started.wait(timeout=2.0), "first command never started"

        # Speak a second command WHILE the first command is still executing
        agent._on_deepgram_utterance("second command")

        # Second command must be dropped (not queued) and user told agent is busy
        time.sleep(0.05)
        assert executed == ["first command"]
        assert agent._ui.command_queue.empty()
        assert any(
            "busy" in str(call.args[0]).lower()
            or "still working" in str(call.args[0]).lower()
            or "running" in str(call.args[0]).lower()
            for call in mock_say.call_args_list
            if call.args
        )

        # Release the first command -> loop exits without executing dropped speech
        release_first.set()
        assert first_done.wait(timeout=2.0)
        agent_thread.join(timeout=2.0)

    assert executed == ["first command"]


def test_local_voice_loop_non_shortcut_does_not_auto_queue_while_busy():
    """Contrast check: _voice_loop sends non-shortcut transcripts to the UI pill, not command_queue."""
    agent = _make_minimal_agent()
    agent._voice_listening = False
    agent._handle_intervention_command = lambda cmd: False

    calls = {"n": 0}

    class FakeListener:
        _pipeline = None

        def listen(self, timeout, abort_check):
            calls["n"] += 1
            if calls["n"] == 1:
                return "open something complex"
            agent._voice_stop.set()
            return ""

    with patch("ice.agent.get_listener", return_value=FakeListener()), \
         patch("ice.agent.try_shortcut", return_value=False), \
         patch("ice.reason.brain_complete", return_value="open something complex"), \
         patch("ice.agent.say"):
        agent._voice_loop()

    # Transcript went to floating_ui.type_transcript, NOT command_queue
    assert agent._ui.command_queue.empty()
    agent._floating_ui.type_transcript.assert_called_once_with("open something complex")
