"""Tests for gating legacy non-kernel routes (_execute_task shortcut, _execute_node shortcut, HostAgent)."""

from __future__ import annotations

from unittest.mock import MagicMock, patch

from ice.agent import Agent
from ice.agents.ufo import AppAgent, AppAgentStatus, CrossAppState, HostAgent, SubGoal
from ice.kernel import safety as safety_mod
from ice.kernel.safety import SafetyGate
from ice.world_model import TaskNode, TaskState


def _make_legacy_agent(monkeypatch, *, confirm_return: bool):
    monkeypatch.setattr(safety_mod, "get_safety_gate", lambda: SafetyGate())
    agent = Agent.__new__(Agent)
    agent.executive = None
    agent._task_active = False
    agent._cancel_plan = False
    agent._floating_ui = MagicMock()
    agent._sm = MagicMock()
    agent._sm.state = MagicMock()
    agent._ui = MagicMock()
    agent._monitor = MagicMock()
    agent.vision_agent = MagicMock()
    agent.vision_agent.grab_raw.return_value = None
    agent.world_state = MagicMock()
    agent.world_state.email_reported = False
    agent.world_state.calendar_reported = False
    agent.world_state.last_ocr_text = ""
    agent.world_state.last_service_result = {}
    agent.memory_agent = MagicMock()
    agent.verifier_agent = MagicMock()
    agent._ambiguous_reference = lambda cmd: False
    agent._shortcut_requires_postcondition = lambda cmd: False
    agent._latest_email_plan = lambda cmd: None
    agent._calendar_read_request = lambda cmd: False
    agent._local_file_request = lambda cmd: False
    agent._try_mcp_fast_path = lambda sub, cmd: None
    asked: list[tuple[str, str]] = []

    def fake_confirm(action_type: str, question: str) -> bool:
        asked.append((action_type, question))
        return confirm_return

    agent._confirm_action = fake_confirm
    return agent, asked


def test_execute_task_shortcut_approve_deny_error(monkeypatch):
    # Deny destructive shortcut ("close tab")
    agent, asked = _make_legacy_agent(monkeypatch, confirm_return=False)
    mock_sc = MagicMock(return_value=True)
    with patch("ice.task_router.dispatch_pre_kernel", return_value=False), \
         patch("ice.agent.try_shortcut", mock_sc), \
         patch("ice.agent.say"):
        assert agent._execute_task("close tab") is False
    assert len(asked) == 1
    assert asked[0][0] == "shortcut"
    assert mock_sc.called is False

    # Approve destructive shortcut ("close tab")
    agent, asked = _make_legacy_agent(monkeypatch, confirm_return=True)
    mock_sc = MagicMock(return_value=True)
    with patch("ice.task_router.dispatch_pre_kernel", return_value=False), \
         patch("ice.agent.try_shortcut", mock_sc), \
         patch("ice.agent.say"):
        assert agent._execute_task("close tab") is True
    assert len(asked) == 1
    mock_sc.assert_called_once_with("close tab")

    # Gate error fails closed
    agent, asked = _make_legacy_agent(monkeypatch, confirm_return=True)
    monkeypatch.setattr(safety_mod, "authorize_action", lambda *a, **kw: (_ for _ in ()).throw(RuntimeError("boom")))
    mock_sc = MagicMock(return_value=True)
    with patch("ice.task_router.dispatch_pre_kernel", return_value=False), \
         patch("ice.agent.try_shortcut", mock_sc), \
         patch("ice.agent.say"):
        assert agent._execute_task("close tab") is False
    assert asked == []
    assert mock_sc.called is False


def test_execute_node_shortcut_approve_deny_error(monkeypatch):
    # Deny -> node FAILED, cancel_plan True, try_shortcut NOT called
    agent, asked = _make_legacy_agent(monkeypatch, confirm_return=False)
    node = TaskNode(id="n1", action="close tab")
    mock_sc = MagicMock(return_value=True)
    with patch("ice.agent.try_shortcut", mock_sc), \
         patch("ice.agent.say"):
        agent._execute_node(node, "close tab")
    assert node.state == TaskState.FAILED
    assert agent._cancel_plan is True
    assert len(asked) == 1
    assert mock_sc.called is False

    # Approve -> calls try_shortcut
    agent, asked = _make_legacy_agent(monkeypatch, confirm_return=True)
    node = TaskNode(id="n2", action="close tab")
    agent.verifier_agent.verify.return_value = MagicMock(success=True, critic_approved=True, reason="ok")
    mock_sc = MagicMock(return_value=True)
    with patch("ice.agent.try_shortcut", mock_sc), \
         patch("ice.agent.time.sleep"), \
         patch("ice.agent.say"):
        agent._execute_node(node, "close tab")
    assert node.state == TaskState.COMPLETED
    assert len(asked) == 1
    mock_sc.assert_called_once_with("close tab")

    # Gate error -> fails closed
    agent, asked = _make_legacy_agent(monkeypatch, confirm_return=True)
    monkeypatch.setattr(safety_mod, "authorize_action", lambda *a, **kw: (_ for _ in ()).throw(RuntimeError("boom")))
    node = TaskNode(id="n3", action="close tab")
    mock_sc = MagicMock(return_value=True)
    with patch("ice.agent.try_shortcut", mock_sc), \
         patch("ice.agent.say"):
        agent._execute_node(node, "close tab")
    assert node.state == TaskState.FAILED
    assert agent._cancel_plan is True
    assert asked == []
    assert mock_sc.called is False


def test_host_agent_switch_to_app_and_app_agent_gate_error_fail_closed(monkeypatch):
    monkeypatch.setattr(safety_mod, "get_safety_gate", lambda: SafetyGate())
    mock_exec = MagicMock(return_value=True)

    # Normal switch_to_app allowed (REVERSIBLE)
    host = HostAgent()
    with patch("ice.act._focus_window_by_title", return_value=False), \
         patch("ice.act.execute", mock_exec), \
         patch("ice.agents.ufo.time.sleep"):
        assert host.switch_to_app("notepad") is True
    mock_exec.assert_called_once()

    # Gate error fails closed in switch_to_app
    mock_exec.reset_mock()
    monkeypatch.setattr(safety_mod, "authorize_action", lambda *a, **kw: (_ for _ in ()).throw(RuntimeError("boom")))
    with patch("ice.act._focus_window_by_title", return_value=False), \
         patch("ice.act.execute", mock_exec):
        assert host.switch_to_app("notepad") is False
    assert mock_exec.called is False

    # Gate error fails closed in AppAgent.execute_sub_goal
    app = AppAgent("notepad")
    sg = SubGoal(id="s1", app_name="notepad", description="type hello", expected_outcome="typed")
    called = MagicMock(return_value=True)
    res = app.execute_sub_goal(sg, CrossAppState(), execute_fn=called)
    assert res.status == AppAgentStatus.FAILED
    assert called.called is False
