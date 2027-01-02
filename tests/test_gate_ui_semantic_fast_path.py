"""Tests for click-label gating and Agent._ui_semantic_fast_path with the real SafetyGate."""

from __future__ import annotations

from unittest.mock import MagicMock

import pytest

from ice.agent import Agent
from ice.kernel import safety as safety_mod
from ice.kernel.models import ActionOrigin, KernelAction, RiskTier
from ice.kernel.safety import SafetyGate


def _make_agent(monkeypatch, *, confirm_return: bool = False):
    monkeypatch.setattr(safety_mod, "get_safety_gate", lambda: SafetyGate())
    agent = Agent.__new__(Agent)
    asked: list[tuple[str, str]] = []
    agent._ui = MagicMock()

    def fake_confirm(action_type: str, question: str) -> bool:
        asked.append((action_type, question))
        return confirm_return

    agent._confirm_action = fake_confirm
    return agent, asked


def _patch_uia(monkeypatch, controls: list[dict]):
    import ice.uia as uia_mod

    clicks: list[str] = []
    types: list[tuple[str, str]] = []
    monkeypatch.setattr(uia_mod, "list_controls", lambda *a, **kw: list(controls))
    monkeypatch.setattr(uia_mod, "click_control", lambda label: (clicks.append(label), True)[1])
    monkeypatch.setattr(uia_mod, "type_into", lambda label, text: (types.append((label, text)), True)[1])
    return clicks, types


@pytest.mark.parametrize(
    "action_type",
    [
        "click",
        "double_click",
        "right_click",
        "triple_click",
        "click_by_role",
        "click_by_text",
        "click_by_selector",
        "click_control",
    ],
)
@pytest.mark.parametrize(
    "label",
    [
        "Send",
        "Pay",
        "Buy",
        "Order",
        "Transfer",
        "Discard",
        "Checkout",
        "Proceed to Payment",
        "Post",
        "Publish",
        "Submit",
        "Reply All",
    ],
)
def test_every_click_type_requires_confirmation_for_risky_button_labels(action_type, label):
    gate = SafetyGate()
    key = "selector" if action_type == "click_by_selector" else "name"
    action = KernelAction(
        action_type=action_type,
        params={key: label},
        thought=f"click {label}",
        origin=ActionOrigin.USER,
    )
    verdict = gate.evaluate(action, transcript=f"click {label}")
    assert verdict.risk == RiskTier.DESTRUCTIVE
    assert verdict.allow is False
    assert verdict.needs_confirm is True


@pytest.mark.parametrize(
    "query",
    [
        "how to send an email",
        "pay bill online",
        "buy a laptop",
        "order pizza",
        "transfer photos to pc",
        "discard git changes",
        "checkout process ux",
        "proceed to payment flow",
        "how to post a blog",
        "publish npm package",
        "submit tax form guide",
        "reply all etiquette",
    ],
)
def test_ordinary_searches_with_button_words_do_not_prompt(query):
    gate = SafetyGate()
    action = KernelAction(
        action_type="search_web",
        params={"query": query},
        thought=query,
        origin=ActionOrigin.USER,
    )
    verdict = gate.evaluate(action, transcript=query)
    assert verdict.risk == RiskTier.REVERSIBLE
    assert verdict.allow is True
    assert verdict.needs_confirm is False


def test_coordinate_click_does_not_match_thought_words():
    gate = SafetyGate()
    action = KernelAction(
        action_type="click",
        params={"x": 100, "y": 200},
        thought="pay buy order transfer discard send",
        origin=ActionOrigin.USER,
    )
    verdict = gate.evaluate(action, transcript="click here")
    assert verdict.risk == RiskTier.REVERSIBLE
    assert verdict.allow is True
    assert verdict.needs_confirm is False


@pytest.mark.parametrize("label", ["Send", "Pay Now", "Buy", "Place Order", "Transfer", "Discard"])
def test_ui_fast_path_risky_button_approve_and_deny(monkeypatch, label):
    controls = [{"name": label, "type": "Button", "rect": {"left": 10, "top": 20}}]

    # Approve
    agent, asked = _make_agent(monkeypatch, confirm_return=True)
    clicks, _ = _patch_uia(monkeypatch, controls)
    resp = agent._ui_semantic_fast_path(f"click ui button named '{label}'")
    assert clicks == [label]
    assert len(asked) == 1
    assert label in asked[0][1]
    assert label in resp

    # Deny
    agent, asked = _make_agent(monkeypatch, confirm_return=False)
    clicks, _ = _patch_uia(monkeypatch, controls)
    resp = agent._ui_semantic_fast_path(f"click ui button named '{label}'")
    assert clicks == []
    assert len(asked) == 1
    assert label in asked[0][1]
    assert "cancelled" in resp.lower() or "blocked" in resp.lower()


def test_ui_fast_path_multiple_matching_buttons_asks_instead_of_clicking(monkeypatch):
    controls = [
        {"name": "Send Email", "type": "Button", "rect": {"left": 10, "top": 20}},
        {"name": "Send SMS", "type": "Button", "rect": {"left": 10, "top": 60}},
    ]
    agent, asked = _make_agent(monkeypatch, confirm_return=True)
    clicks, _ = _patch_uia(monkeypatch, controls)

    resp = agent._ui_semantic_fast_path("click ui button named Send")

    assert clicks == []
    assert asked == []
    assert "Send Email" in resp and "Send SMS" in resp


def test_ui_fast_path_mismatched_label_confirms_exact_label_once(monkeypatch):
    controls = [
        {"name": "Archive All Messages", "type": "Button", "rect": {"left": 10, "top": 20}},
    ]
    agent, asked = _make_agent(monkeypatch, confirm_return=False)
    clicks, _ = _patch_uia(monkeypatch, controls)

    resp = agent._ui_semantic_fast_path("click ui button named Archive")

    assert clicks == []
    assert len(asked) == 1
    assert "Archive All Messages" in asked[0][1]
    assert "cancelled" in resp.lower()

    agent, asked = _make_agent(monkeypatch, confirm_return=True)
    clicks, _ = _patch_uia(monkeypatch, controls)
    resp = agent._ui_semantic_fast_path("click ui button named Archive")
    assert clicks == ["Archive All Messages"]
    assert len(asked) == 1
    assert "Archive All Messages" in asked[0][1]


def test_ui_fast_path_safe_exact_button_click_unprompted(monkeypatch):
    controls = [{"name": "Details", "type": "Button", "rect": {"left": 5, "top": 5}}]
    agent, asked = _make_agent(monkeypatch, confirm_return=False)
    clicks, _ = _patch_uia(monkeypatch, controls)

    resp = agent._ui_semantic_fast_path("click ui button named Details")

    assert clicks == ["Details"]
    assert asked == []
    assert "Details" in resp


def test_ui_fast_path_multiple_text_fields_asks_which(monkeypatch):
    controls = [
        {"name": "Search", "type": "Edit", "rect": {"left": 0, "top": 0}},
        {"name": "Message", "type": "Edit", "rect": {"left": 0, "top": 40}},
    ]
    agent, asked = _make_agent(monkeypatch, confirm_return=True)
    _, types = _patch_uia(monkeypatch, controls)

    resp = agent._ui_semantic_fast_path("type 'hello' in text field")

    assert types == []
    assert asked == []
    assert "Search" in resp and "Message" in resp


def test_ui_fast_path_single_text_field_and_password_blocked(monkeypatch):
    # Safe single text field
    agent, asked = _make_agent(monkeypatch, confirm_return=False)
    _, types = _patch_uia(monkeypatch, [{"name": "Notes", "type": "Edit", "rect": {"left": 0, "top": 0}}])
    resp = agent._ui_semantic_fast_path("type 'hello' in text field")
    assert types == [("Notes", "hello")]
    assert asked == []
    assert "entered" in resp.lower()

    # Password field blocked by real SafetyGate
    agent, asked = _make_agent(monkeypatch, confirm_return=True)
    _, types = _patch_uia(monkeypatch, [{"name": "Password", "type": "Edit", "rect": {"left": 0, "top": 0}}])
    resp = agent._ui_semantic_fast_path("type 'secret' in text field")
    assert types == []
    assert asked == []
    assert "blocked" in resp.lower()


def test_ui_fast_path_locate_button_stays_unprompted(monkeypatch):
    controls = [{"name": "Send", "type": "Button", "rect": {"left": 12, "top": 34}}]
    agent, asked = _make_agent(monkeypatch, confirm_return=False)
    clicks, types = _patch_uia(monkeypatch, controls)

    resp = agent._ui_semantic_fast_path("where is the visible button")

    assert clicks == []
    assert types == []
    assert asked == []
    assert "'Send'" in resp and "(12, 34)" in resp


def test_ui_fast_path_popup_dismiss_confirms_exact_label_and_handles_multi(monkeypatch):
    # Single dismiss button requires confirmation with exact label
    agent, asked = _make_agent(monkeypatch, confirm_return=False)
    clicks, _ = _patch_uia(monkeypatch, [{"name": "Cancel", "type": "Button", "rect": {}}])
    resp = agent._ui_semantic_fast_path("dismiss the popup")
    assert clicks == []
    assert len(asked) == 1 and "Cancel" in asked[0][1]
    assert "cancelled" in resp.lower()

    # Approve clicks the exact label
    agent, asked = _make_agent(monkeypatch, confirm_return=True)
    clicks, _ = _patch_uia(monkeypatch, [{"name": "Cancel", "type": "Button", "rect": {}}])
    resp = agent._ui_semantic_fast_path("dismiss the popup")
    assert clicks == ["Cancel"]
    assert len(asked) == 1 and "Cancel" in asked[0][1]

    # Multiple dismiss buttons asks instead of guessing
    agent, asked = _make_agent(monkeypatch, confirm_return=True)
    clicks, _ = _patch_uia(
        monkeypatch,
        [
            {"name": "Cancel", "type": "Button", "rect": {}},
            {"name": "Close", "type": "Button", "rect": {}},
        ],
    )
    resp = agent._ui_semantic_fast_path("dismiss the dialog")
    assert clicks == []
    assert asked == []
    assert "Cancel" in resp and "Close" in resp


def test_ui_fast_path_gate_error_fails_closed(monkeypatch):
    controls = [{"name": "Send", "type": "Button", "rect": {"left": 10, "top": 20}}]
    agent, asked = _make_agent(monkeypatch, confirm_return=True)
    clicks, types = _patch_uia(monkeypatch, controls)

    def boom(*args, **kwargs):
        raise RuntimeError("gate boom")

    monkeypatch.setattr(safety_mod, "authorize_action", boom)

    resp = agent._ui_semantic_fast_path("click ui button named Send")
    assert clicks == []
    assert types == []
    assert asked == []
    assert "stopped it" in resp.lower()
