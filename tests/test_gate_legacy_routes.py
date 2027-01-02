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


def test_execute_node_mcp_branch_approve_deny_error(monkeypatch):
    mcp_decision = {
        "action": "mcp_call",
        "params": {"server": "google_workspace", "tool": "gmail.send_email", "arguments": {"to": "a@b.com", "body": "hi"}},
        "thought": "send email",
    }

    # Deny -> stops whole plan, executor NOT called
    agent, asked = _make_legacy_agent(monkeypatch, confirm_return=False)
    agent._try_mcp_fast_path = lambda sub, cmd: mcp_decision
    agent.executor_agent = MagicMock()
    node = TaskNode(id="m1", action="send email")
    with patch("ice.agent.get_active_window", return_value=None), patch("ice.agent.say"):
        agent._execute_node(node, "send email to a@b.com")
    assert node.state == TaskState.FAILED
    assert agent._cancel_plan is True
    assert len(asked) == 1 and asked[0][0] == "mcp_call"
    assert agent.executor_agent.execute.called is False

    # Approve -> executor called once
    agent, asked = _make_legacy_agent(monkeypatch, confirm_return=True)
    agent._try_mcp_fast_path = lambda sub, cmd: mcp_decision
    agent.executor_agent = MagicMock()
    agent.executor_agent.execute.return_value = True
    agent.verifier_agent.verify.return_value = MagicMock(success=True, critic_approved=True, reason="ok")
    node = TaskNode(id="m2", action="send email")
    with patch("ice.agent.get_active_window", return_value=None), patch("ice.agent.time.sleep"), patch("ice.agent.say"):
        agent._execute_node(node, "send email to a@b.com")
    assert node.state == TaskState.COMPLETED
    assert len(asked) == 1 and asked[0][0] == "mcp_call"
    assert agent.executor_agent.execute.call_count == 1

    # Gate error -> fails closed, stops whole plan
    agent, asked = _make_legacy_agent(monkeypatch, confirm_return=True)
    agent._try_mcp_fast_path = lambda sub, cmd: mcp_decision
    agent.executor_agent = MagicMock()
    monkeypatch.setattr(safety_mod, "authorize_action", lambda *a, **kw: (_ for _ in ()).throw(RuntimeError("boom")))
    node = TaskNode(id="m3", action="send email")
    with patch("ice.agent.get_active_window", return_value=None), patch("ice.agent.say"):
        agent._execute_node(node, "send email to a@b.com")
    assert node.state == TaskState.FAILED
    assert agent._cancel_plan is True
    assert asked == []
    assert agent.executor_agent.execute.called is False


def test_execute_node_specialist_branch_approve_deny_error(monkeypatch):
    from types import SimpleNamespace
    spec = SimpleNamespace(
        action="whatsapp_send_message",
        params={"contact": "Alice", "message": "hello"},
        thought="send whatsapp",
    )

    # Deny
    agent, asked = _make_legacy_agent(monkeypatch, confirm_return=False)
    agent.executor_agent = MagicMock()
    node = TaskNode(id="s1", action="message alice")
    with patch("ice.app_skills.specialist_action", return_value=spec), \
         patch("ice.agent.get_active_window", return_value=None), \
         patch("ice.agent.say"):
        agent._execute_node(node, "send hello to alice on whatsapp")
    assert node.state == TaskState.FAILED
    assert agent._cancel_plan is True
    assert len(asked) == 1 and asked[0][0] == "whatsapp_send_message"
    assert agent.executor_agent.execute.called is False

    # Approve
    agent, asked = _make_legacy_agent(monkeypatch, confirm_return=True)
    agent.executor_agent = MagicMock()
    agent.executor_agent.execute.return_value = True
    agent.verifier_agent.verify.return_value = MagicMock(success=True, critic_approved=True, reason="ok")
    node = TaskNode(id="s2", action="message alice")
    with patch("ice.app_skills.specialist_action", return_value=spec), \
         patch("ice.agent.get_active_window", return_value=None), \
         patch("ice.agent.time.sleep"), \
         patch("ice.agent.say"):
        agent._execute_node(node, "send hello to alice on whatsapp")
    assert node.state == TaskState.COMPLETED
    assert len(asked) == 1
    assert agent.executor_agent.execute.call_count == 1

    # Error
    agent, asked = _make_legacy_agent(monkeypatch, confirm_return=True)
    agent.executor_agent = MagicMock()
    monkeypatch.setattr(safety_mod, "authorize_action", lambda *a, **kw: (_ for _ in ()).throw(RuntimeError("boom")))
    node = TaskNode(id="s3", action="message alice")
    with patch("ice.app_skills.specialist_action", return_value=spec), \
         patch("ice.agent.get_active_window", return_value=None), \
         patch("ice.agent.say"):
        agent._execute_node(node, "send hello to alice on whatsapp")
    assert node.state == TaskState.FAILED
    assert agent._cancel_plan is True
    assert asked == []
    assert agent.executor_agent.execute.called is False


def test_execute_node_llm_vision_branch_approve_deny_error(monkeypatch):
    from ice.agents.reasoning_agent import ActionDecision
    llm_decision = ActionDecision(
        action="click",
        params={"name": "Submit"},
        thought="click submit button",
        confidence=0.9,
        tier_used=2,
    )

    # Deny -> real SafetyGate rates click Submit as DESTRUCTIVE, stops whole plan
    agent, asked = _make_legacy_agent(monkeypatch, confirm_return=False)
    agent.vision_agent.perceive.return_value = (None, None)
    agent.reasoning_agent = MagicMock()
    agent.reasoning_agent.decide.return_value = llm_decision
    agent.executor_agent = MagicMock()
    node = TaskNode(id="l1", action="finish form")
    with patch("ice.agent.get_active_window", return_value=None), patch("ice.agent.say"):
        agent._execute_node(node, "finish form")
    assert node.state == TaskState.FAILED
    assert agent._cancel_plan is True
    assert len(asked) == 1 and "Submit" in asked[0][1]
    assert agent.executor_agent.execute.called is False

    # Approve
    agent, asked = _make_legacy_agent(monkeypatch, confirm_return=True)
    agent.vision_agent.perceive.return_value = (None, None)
    agent.reasoning_agent = MagicMock()
    agent.reasoning_agent.decide.return_value = llm_decision
    agent.executor_agent = MagicMock()
    agent.executor_agent.execute.return_value = True
    agent.verifier_agent.verify.return_value = MagicMock(success=True, critic_approved=True, reason="ok")
    node = TaskNode(id="l2", action="finish form")
    with patch("ice.agent.get_active_window", return_value=None), patch("ice.agent.time.sleep"), patch("ice.agent.say"):
        agent._execute_node(node, "finish form")
    assert node.state == TaskState.COMPLETED
    assert len(asked) == 1 and "Submit" in asked[0][1]
    assert agent.executor_agent.execute.call_count == 1

    # Error
    agent, asked = _make_legacy_agent(monkeypatch, confirm_return=True)
    agent.vision_agent.perceive.return_value = (None, None)
    agent.reasoning_agent = MagicMock()
    agent.reasoning_agent.decide.return_value = llm_decision
    agent.executor_agent = MagicMock()
    monkeypatch.setattr(safety_mod, "authorize_action", lambda *a, **kw: (_ for _ in ()).throw(RuntimeError("boom")))
    node = TaskNode(id="l3", action="finish form")
    with patch("ice.agent.get_active_window", return_value=None), patch("ice.agent.say"):
        agent._execute_node(node, "finish form")
    assert node.state == TaskState.FAILED
    assert agent._cancel_plan is True
    assert asked == []
    assert agent.executor_agent.execute.called is False
