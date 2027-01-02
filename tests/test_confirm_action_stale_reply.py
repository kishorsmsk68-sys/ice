"""Tests for Task 3: _confirm_action must never accept replies queued before the question."""

from __future__ import annotations

import threading
from types import SimpleNamespace
from unittest.mock import MagicMock, patch

from ice.agent import Agent
from ice.ui_server import InterventionCommandQueue


def _make_agent() -> Agent:
    agent = Agent.__new__(Agent)
    agent._abort = threading.Event()
    agent._task_active = True
    agent._awaiting_confirmation = False
    agent._floating_ui = None  # force command_queue fallback path
    agent._ui = SimpleNamespace(command_queue=InterventionCommandQueue(), emit=MagicMock())
    return agent


def test_stale_yes_before_question_is_not_accepted():
    agent = _make_agent()
    agent._ui.command_queue.put_nowait("yes")

    def fake_say(msg: str) -> None:
        # No fresh reply arrives; trigger abort right after speaking to end wait immediately
        agent._abort.set()

    with patch("ice.agent.say", side_effect=fake_say):
        approved = agent._confirm_action("delete_file", "Delete file?")

    assert approved is False
    # Pre-existing queued item is preserved (not swallowed or accepted as confirmation)
    assert agent._ui.command_queue.get_nowait() == "yes"


def test_stale_yes_ignored_when_fresh_no_arrives():
    agent = _make_agent()
    agent._ui.command_queue.put_nowait("yes")

    def fake_say(msg: str) -> None:
        agent._ui.command_queue.put_nowait("no")

    with patch("ice.agent.say", side_effect=fake_say):
        approved = agent._confirm_action("delete_file", "Delete file?")

    assert approved is False
    assert agent._ui.command_queue.get_nowait() == "yes"


def test_stale_no_ignored_when_fresh_yes_arrives():
    agent = _make_agent()
    agent._ui.command_queue.put_nowait("no")

    def fake_say(msg: str) -> None:
        agent._ui.command_queue.put_nowait("yes")

    with patch("ice.agent.say", side_effect=fake_say):
        approved = agent._confirm_action("delete_file", "Delete file?")

    assert approved is True
    assert agent._ui.command_queue.get_nowait() == "no"
