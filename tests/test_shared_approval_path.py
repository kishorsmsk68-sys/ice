"""Tests for the unified shared approval path (popup + voice + no-popup) and 'Close' button gating."""

from __future__ import annotations

import threading
import time
from types import SimpleNamespace
from unittest.mock import MagicMock, patch

import pytest

from ice.agent import Agent
from ice.kernel.models import ActionOrigin, KernelAction, RiskTier
from ice.kernel.safety import SafetyGate
from ice.ui_server import InterventionCommandQueue


def _make_agent(*, with_popup: bool) -> tuple[Agent, list[dict]]:
    agent = Agent.__new__(Agent)
    agent._abort = threading.Event()
    agent._stop_requested = threading.Event()
    agent._voice_stop = threading.Event()
    agent._gesture_stop = threading.Event()
    agent._task_active = True
    agent._awaiting_confirmation = False
    agent._active_confirm = None
    agent._voice_listening = False
    agent._handle_intervention_command = lambda cmd: False
    agent._ui = SimpleNamespace(command_queue=InterventionCommandQueue(), emit=MagicMock())
    emitted_popups: list[dict] = []

    if with_popup:
        ready = threading.Event()
        ready.set()
        agent._floating_ui = SimpleNamespace(
            _ready=ready,
            emit=lambda kind, payload: emitted_popups.append(payload) if kind == "approval" else None,
            set_amplitude=lambda *a: None,
            set_live_transcript=lambda *a: None,
            show_for_voice=lambda *a: None,
            type_transcript=lambda *a: None,
        )
    else:
        agent._floating_ui = None
    return agent, emitted_popups


@pytest.mark.parametrize("reply,expected", [("no", False), ("yes", True), ("maybe later", False)])
def test_popup_answered_by_deepgram_speech_and_consumed(reply, expected):
    agent, popups = _make_agent(with_popup=True)
    result: dict[str, bool] = {}

    with patch("ice.agent.say"):
        t = threading.Thread(
            target=lambda: result.__setitem__("ok", agent._confirm_action("close_window", "Close window?")),
            daemon=True,
        )
        t.start()
        deadline = time.monotonic() + 2.0
        while not popups and time.monotonic() < deadline:
            time.sleep(0.01)
        assert len(popups) == 1

        # Speak reply through Deepgram while popup is open
        agent._on_deepgram_utterance(reply)
        t.join(timeout=2.0)

    assert result["ok"] is expected
    # Popup's shared Event is set so the card closes immediately
    assert popups[0]["done"].is_set()
    assert popups[0]["decision"]["value"] is expected
    # Consumed reply must NOT sit in command_queue or run later
    assert agent._ui.command_queue.empty()


@pytest.mark.parametrize("reply,expected", [("no", False), ("yes", True), ("blah blah", False)])
def test_popup_answered_by_whisper_voice_loop_and_consumed(reply, expected):
    agent, popups = _make_agent(with_popup=True)
    result: dict[str, bool] = {}
    calls = {"n": 0}

    class FakeListener:
        _pipeline = None

        def listen(self, timeout, abort_check):
            calls["n"] += 1
            if calls["n"] == 1:
                deadline = time.monotonic() + 2.0
                while not popups and time.monotonic() < deadline:
                    time.sleep(0.01)
                return reply
            agent._voice_stop.set()
            return ""

    with patch("ice.agent.say"), \
         patch("ice.agent.get_listener", return_value=FakeListener()), \
         patch("ice.agent.try_shortcut") as mock_sc:
        vt = threading.Thread(target=agent._voice_loop, daemon=True)
        ct = threading.Thread(
            target=lambda: result.__setitem__("ok", agent._confirm_action("close_window", "Close window?")),
            daemon=True,
        )
        ct.start()
        vt.start()
        ct.join(timeout=2.0)
        vt.join(timeout=2.0)

    assert result["ok"] is expected
    assert popups[0]["done"].is_set()
    assert popups[0]["decision"]["value"] is expected
    assert agent._ui.command_queue.empty()
    assert mock_sc.called is False


def test_popup_answered_by_gui_button_click():
    agent, popups = _make_agent(with_popup=True)
    result: dict[str, bool] = {}

    with patch("ice.agent.say"):
        t = threading.Thread(
            target=lambda: result.__setitem__("ok", agent._confirm_action("close_window", "Close window?")),
            daemon=True,
        )
        t.start()
        deadline = time.monotonic() + 2.0
        while not popups and time.monotonic() < deadline:
            time.sleep(0.01)
        assert len(popups) == 1
        with popups[0]["lock"]:
            popups[0]["decision"]["value"] = False
            popups[0]["done"].set()
        t.join(timeout=2.0)

    assert result["ok"] is False
    assert agent._ui.command_queue.empty()


def test_no_popup_silence_timeout_and_unclear_mean_no():
    # Timeout / silence
    agent, _ = _make_agent(with_popup=False)
    with patch("ice.agent.say"):
        assert agent._confirm_action("close_window", "Close window?", timeout=0.1) is False

    # Unclear speech -> denied and consumed
    agent, _ = _make_agent(with_popup=False)
    def fake_say(_msg):
        agent._ui.command_queue.put_nowait("purple elephant")
    with patch("ice.agent.say", side_effect=fake_say):
        assert agent._confirm_action("close_window", "Close window?", timeout=1.0) is False
    assert agent._ui.command_queue.empty()

    # Stale reply before question is ignored and preserved
    agent, _ = _make_agent(with_popup=False)
    agent._ui.command_queue.put_nowait("yes")
    with patch("ice.agent.say"):
        assert agent._confirm_action("close_window", "Close window?", timeout=0.1) is False
    assert agent._ui.command_queue.get_nowait() == "yes"


@pytest.mark.parametrize(
    "action_type,label",
    [
        ("click", "Close"),
        ("click_by_role", "Close"),
        ("click_control", "Close"),
        ("double_click", "Close"),
        ("click", "Close window"),
        ("click", "Close tab"),
        ("click", "Close dialog"),
        ("click", "Close without saving"),
    ],
)
def test_close_button_label_requires_confirmation(action_type, label):
    gate = SafetyGate()
    action = KernelAction(action_type=action_type, params={"name": label}, origin=ActionOrigin.USER)
    verdict = gate.evaluate(action, transcript="close window")
    assert verdict.risk == RiskTier.DESTRUCTIVE
    assert verdict.allow is False
    assert verdict.needs_confirm is True


@pytest.mark.parametrize(
    "action_type,params,thought",
    [
        ("search_web", {"query": "shops close to me"}, "shops close to me"),
        ("search_web", {"query": "close friend quotes"}, "close friend quotes"),
        ("click", {"name": "Closed Deals"}, "open closed deals"),
        ("click", {"x": 50, "y": 50}, "close window"),
    ],
)
def test_ordinary_close_words_do_not_prompt(action_type, params, thought):
    gate = SafetyGate()
    action = KernelAction(action_type=action_type, params=params, thought=thought, origin=ActionOrigin.USER)
    verdict = gate.evaluate(action, transcript=thought)
    assert verdict.risk == RiskTier.REVERSIBLE
    assert verdict.allow is True
    assert verdict.needs_confirm is False


def _wire_real_intervention(agent: Agent) -> list[str]:
    queued: list[str] = ["pending follow-up"]
    agent._cancel_plan = False
    agent._pending_clarification = None
    agent._sm = MagicMock()
    agent._sm.is_idle.return_value = False
    agent._runner = SimpleNamespace(clear=queued.clear)
    agent._floating_ui.restore_after_task = lambda *a, **kw: None
    # Remove test lambda override so real Agent._handle_intervention_command runs
    if "_handle_intervention_command" in agent.__dict__:
        del agent.__dict__["_handle_intervention_command"]
    return queued


@pytest.mark.parametrize("phrase", ["Stop.", "Cancel!"])
def test_deepgram_punctuated_stop_cancel_stops_whole_task_during_confirmation(phrase):
    agent, popups = _make_agent(with_popup=True)
    queued = _wire_real_intervention(agent)
    result: dict[str, bool] = {}

    with patch("ice.agent.say"):
        t = threading.Thread(
            target=lambda: result.__setitem__("ok", agent._confirm_action("close_window", "Close window?")),
            daemon=True,
        )
        t.start()
        deadline = time.monotonic() + 2.0
        while not popups and time.monotonic() < deadline:
            time.sleep(0.01)
        assert len(popups) == 1

        agent._on_deepgram_utterance(phrase)
        t.join(timeout=2.0)

    assert result["ok"] is False
    assert popups[0]["done"].is_set()
    assert popups[0]["decision"]["value"] is False
    assert agent._stop_requested.is_set()
    assert agent._cancel_plan is True
    assert agent._task_active is False
    assert queued == []
    assert agent._ui.command_queue.empty()


@pytest.mark.parametrize("phrase", ["Stop.", "Cancel!"])
def test_whisper_punctuated_stop_cancel_stops_whole_task_during_confirmation(phrase):
    agent, popups = _make_agent(with_popup=True)
    queued = _wire_real_intervention(agent)
    result: dict[str, bool] = {}
    calls = {"n": 0}

    class FakeListener:
        _pipeline = None

        def listen(self, timeout, abort_check):
            calls["n"] += 1
            if calls["n"] == 1:
                deadline = time.monotonic() + 2.0
                while not popups and time.monotonic() < deadline:
                    time.sleep(0.01)
                return phrase
            agent._voice_stop.set()
            return ""

    with patch("ice.agent.say"), \
         patch("ice.agent.get_listener", return_value=FakeListener()), \
         patch("ice.agent.try_shortcut") as mock_sc:
        vt = threading.Thread(target=agent._voice_loop, daemon=True)
        ct = threading.Thread(
            target=lambda: result.__setitem__("ok", agent._confirm_action("close_window", "Close window?")),
            daemon=True,
        )
        ct.start()
        vt.start()
        ct.join(timeout=2.0)
        vt.join(timeout=2.0)

    assert result["ok"] is False
    assert popups[0]["done"].is_set()
    assert popups[0]["decision"]["value"] is False
    assert agent._stop_requested.is_set()
    assert agent._cancel_plan is True
    assert agent._task_active is False
    assert queued == []
    assert agent._ui.command_queue.empty()
    assert mock_sc.called is False
