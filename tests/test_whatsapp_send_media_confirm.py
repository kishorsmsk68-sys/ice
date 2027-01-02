"""Tests for Task 4: whatsapp_send_media requires confirmation exactly once."""

from __future__ import annotations

import threading
from types import SimpleNamespace
from unittest.mock import MagicMock, patch

from ice.agent import Agent
from ice.kernel.executive import Executive
from ice.kernel.models import (
    ActionOrigin,
    KernelAction,
    Observation,
    ObservationSource,
    RiskTier,
    SafetyVerdict,
)
from ice.kernel.state_manager import KernelStateManager
from ice.ui_server import InterventionCommandQueue


def _make_agent(confirm_return: bool) -> tuple[Agent, list[str]]:
    prompts: list[str] = []
    agent = Agent.__new__(Agent)
    agent._abort = threading.Event()
    agent._stop_requested = threading.Event()
    agent._task_active = False
    agent._awaiting_confirmation = False
    agent._ui = SimpleNamespace(command_queue=InterventionCommandQueue(), emit=MagicMock())
    agent._floating_ui = MagicMock()
    agent._sm = MagicMock()
    agent.world_state = SimpleNamespace(
        reset_for_new_task=MagicMock(),
        update_from_window_context=MagicMock(),
        last_speech="",
    )
    agent.vision_agent = MagicMock()
    agent.vision_agent.grab_raw.return_value = None
    agent.memory_agent = MagicMock()
    agent.executive = Executive(state_manager=KernelStateManager())

    def fake_confirm(action_key: str, question: str) -> bool:
        prompts.append(f"confirm:{action_key}")
        return confirm_return

    agent._confirm_action = fake_confirm
    return agent, prompts


def _run_media_task(
    *,
    safety_verdict: SafetyVerdict,
    approval_return: bool,
    confirm_return: bool,
) -> tuple[bool, list[str], int]:
    agent, prompts = _make_agent(confirm_return=confirm_return)
    wa_kernel = MagicMock()
    wa_kernel.execute_sync.return_value = SimpleNamespace(success=True, operation_id="op_1")

    def fake_decide(*args, **kwargs):
        return {
            "action": "whatsapp_send_media",
            "params": {"contact": "Mom", "media_path": "C:/pic.png", "caption": "hi"},
            "thought": "send media",
        }

    def fake_approval(action_type, params, reason):
        prompts.append(f"approval:{action_type}")
        return approval_return

    with patch("ice.agent.say"), \
         patch("ice.agent.say_async_acknowledgment"), \
         patch("ice.kernel.executive.say"), \
         patch("ice.reason.decide", side_effect=fake_decide), \
         patch("ice.skills.whatsapp.kernel.get_whatsapp_kernel", return_value=wa_kernel), \
         patch("ice.kernel.safety.get_safety_gate") as mock_gate, \
         patch("ice.safety._approval_handler", fake_approval), \
         patch("ice.agent.get_active_window", return_value=None):
        mock_gate.return_value.evaluate.return_value = safety_verdict
        ok = agent._execute_task_kernel("send pic.png to Mom on whatsapp")

    return ok, prompts, wa_kernel.execute_sync.call_count


def test_grounded_send_media_prompts_once_and_respects_deny_and_approve():
    allow = SafetyVerdict(
        allow=True, needs_confirm=False, reason="grounded", risk=RiskTier.SENSITIVE, origin=ActionOrigin.USER
    )
    ok_deny, prompts_deny, sends_deny = _run_media_task(
        safety_verdict=allow, approval_return=False, confirm_return=False
    )
    assert ok_deny is False
    # authorize_action now forces local confirmation for sends (skips Gemini, prompts ONCE)
    assert prompts_deny == ["approval:whatsapp_send_media"]
    assert sends_deny == 0

    ok_allow, prompts_allow, sends_allow = _run_media_task(
        safety_verdict=allow, approval_return=True, confirm_return=False
    )
    assert ok_allow is True
    assert prompts_allow == ["approval:whatsapp_send_media"]
    assert sends_allow == 1


def test_safety_gate_approved_send_media_does_not_prompt_twice():
    ask = SafetyVerdict(
        allow=False, needs_confirm=True, reason="ungrounded", risk=RiskTier.SENSITIVE, origin=ActionOrigin.SCREEN
    )
    ok_deny, prompts_deny, sends_deny = _run_media_task(
        safety_verdict=ask, approval_return=False, confirm_return=True
    )
    assert ok_deny is False
    assert prompts_deny == ["approval:whatsapp_send_media"]
    assert sends_deny == 0

    ok_allow, prompts_allow, sends_allow = _run_media_task(
        safety_verdict=ask, approval_return=True, confirm_return=False
    )
    assert ok_allow is True
    # Must prompt EXACTLY ONCE (via Executive approval handler), NOT a second time via _confirm_action
    assert prompts_allow == ["approval:whatsapp_send_media"]
    assert sends_allow == 1
