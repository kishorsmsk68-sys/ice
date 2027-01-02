"""Tests for gating task_router.try_cloud_offload with the real SafetyGate and a fake cloud."""

from __future__ import annotations

from unittest.mock import MagicMock

from ice.agent import Agent
from ice.kernel import safety as safety_mod
from ice.kernel.safety import SafetyGate
from ice.task_router import try_cloud_offload


class FakeCloudBridge:
    def __init__(self, brain_id: str = "research"):
        self.enabled = True
        self.brain_id = brain_id
        self.calls: list[tuple[str, bool]] = []

    def maybe_offload(self, goal: str, *, auto_submit: bool = False):
        self.calls.append((goal, auto_submit))
        if not auto_submit:
            return {"decision": {"brain_id": self.brain_id, "needs_clarification": False}}
        return {"job": {"job_id": "job-42", "status": "QUEUED"}}


def _make_agent(monkeypatch, *, confirm_return: bool, bridge: FakeCloudBridge):
    monkeypatch.setenv("ICE_CLOUD_OFFLOAD_ENABLED", "1")
    monkeypatch.setenv("ICE_CLOUD_OFFLOAD_BRAINS", "research,system")
    monkeypatch.setattr(safety_mod, "get_safety_gate", lambda: SafetyGate())
    import ice.speak as speak_mod
    monkeypatch.setattr(speak_mod, "say", lambda *a, **kw: None)
    agent = Agent.__new__(Agent)
    agent._ui = MagicMock()
    agent.cloud_bridge = bridge
    asked: list[tuple[str, str]] = []

    def fake_confirm(action_type: str, question: str) -> bool:
        asked.append((action_type, question))
        return confirm_return

    agent._confirm_action = fake_confirm
    return agent, asked


def test_cloud_offload_approve_shows_destination_and_payload_and_skips_gemini(monkeypatch):
    bridge = FakeCloudBridge("research")
    agent, asked = _make_agent(monkeypatch, confirm_return=True, bridge=bridge)
    mock_post = MagicMock()
    monkeypatch.setattr("httpx.post", mock_post)

    goal = "research solar panels for home"
    assert try_cloud_offload(agent, goal) is True
    assert len(asked) == 1
    assert asked[0][0] == "cloud_upload"
    assert "ICE Cloud (research)" in asked[0][1]
    assert goal in asked[0][1]
    assert mock_post.called is False
    assert bridge.calls == [(goal, False), (goal, True)]


def test_cloud_offload_deny_blocks_submit(monkeypatch):
    bridge = FakeCloudBridge("research")
    agent, asked = _make_agent(monkeypatch, confirm_return=False, bridge=bridge)

    goal = "research private notes summary"
    assert try_cloud_offload(agent, goal) is True
    assert len(asked) == 1
    assert "ICE Cloud (research)" in asked[0][1]
    assert goal in asked[0][1]
    assert bridge.calls == [(goal, False)]


def test_cloud_offload_gate_error_fails_closed(monkeypatch):
    bridge = FakeCloudBridge("research")
    agent, asked = _make_agent(monkeypatch, confirm_return=True, bridge=bridge)

    def boom(*args, **kwargs):
        raise RuntimeError("gate boom")

    monkeypatch.setattr(safety_mod, "authorize_action", boom)

    goal = "research secret draft"
    assert try_cloud_offload(agent, goal) is True
    assert asked == []
    assert bridge.calls == [(goal, False)]
