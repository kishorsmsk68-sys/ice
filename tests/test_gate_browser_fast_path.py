"""Tests for gating Agent._browser_fast_path with the real SafetyGate and authorize_action."""

from __future__ import annotations

from unittest.mock import MagicMock

import pytest

from ice.agent import Agent
from ice.kernel import safety as safety_mod
from ice.kernel.safety import SafetyGate


def _make_agent(monkeypatch, *, confirm_return: bool = False):
    """Build a minimal Agent wired to a fresh real SafetyGate and mocked UI/browser."""
    monkeypatch.setattr(safety_mod, "get_safety_gate", lambda: SafetyGate())
    agent = Agent.__new__(Agent)
    asked: list[tuple[str, str]] = []
    agent._ui = MagicMock()

    def fake_confirm(action_type: str, question: str) -> bool:
        asked.append((action_type, question))
        return confirm_return

    agent._confirm_action = fake_confirm
    return agent, asked


def _patch_browser(monkeypatch):
    import ice.browser as browser_mod

    calls: list[tuple[str, tuple]] = []
    monkeypatch.setattr(browser_mod, "open_managed_browser", lambda *a: (calls.append(("open_managed_browser", a)), True)[1])
    monkeypatch.setattr(browser_mod, "goto_url", lambda *a: (calls.append(("goto_url", a)), True)[1])
    monkeypatch.setattr(browser_mod, "search_web", lambda *a: (calls.append(("search_web", a)), True)[1])
    monkeypatch.setattr(browser_mod, "open_new_tab", lambda *a: (calls.append(("open_new_tab", a)), True)[1])
    monkeypatch.setattr(browser_mod, "close_tab", lambda *a: (calls.append(("close_tab", a)), True)[1])
    monkeypatch.setattr(browser_mod, "close_browser", lambda *a: (calls.append(("close_browser", a)), True)[1])
    monkeypatch.setattr(browser_mod, "go_back", lambda *a: (calls.append(("go_back", a)), True)[1])
    monkeypatch.setattr(browser_mod, "page_info", lambda *a: (calls.append(("page_info", a)), {"url": "https://example.com", "title": "Example"})[1])
    return calls


@pytest.mark.parametrize(
    "command,expected_call",
    [
        ("open chrome", "open_managed_browser"),
        ("open edge", "open_managed_browser"),
        ("open browser", "open_managed_browser"),
        ("open browser and navigate to https://example.com", "goto_url"),
        ("open a new browser tab", "open_new_tab"),
        ("new browser tab", "open_new_tab"),
        ("search for python tutorials", "search_web"),
        ("google search about weather in london", "search_web"),
        ("read the page title in the browser", "page_info"),
    ],
)
def test_opening_and_searching_do_not_prompt(monkeypatch, command, expected_call):
    agent, asked = _make_agent(monkeypatch, confirm_return=False)
    calls = _patch_browser(monkeypatch)

    resp = agent._browser_fast_path(command)

    assert resp is not None
    assert asked == []
    assert any(name == expected_call for name, _ in calls)


@pytest.mark.parametrize(
    "command,expected_fn,expected_action_type",
    [
        ("close that tab in the browser", "close_tab", "close_tab"),
        ("close browser", "close_browser", "close_browser"),
        ("close the browser", "close_browser", "close_browser"),
    ],
)
def test_close_tab_and_browser_approve(monkeypatch, command, expected_fn, expected_action_type):
    agent, asked = _make_agent(monkeypatch, confirm_return=True)
    calls = _patch_browser(monkeypatch)

    resp = agent._browser_fast_path(command)

    assert resp is not None
    assert "closed" in resp.lower()
    assert len(asked) == 1
    assert asked[0][0] == expected_action_type
    assert any(name == expected_fn for name, _ in calls)


@pytest.mark.parametrize(
    "command,expected_fn,expected_action_type",
    [
        ("close that tab in the browser", "close_tab", "close_tab"),
        ("close the browser", "close_browser", "close_browser"),
    ],
)
def test_close_tab_and_browser_deny(monkeypatch, command, expected_fn, expected_action_type):
    agent, asked = _make_agent(monkeypatch, confirm_return=False)
    calls = _patch_browser(monkeypatch)

    resp = agent._browser_fast_path(command)

    assert resp is not None
    assert "cancelled" in resp.lower() or "blocked" in resp.lower()
    assert len(asked) == 1
    assert asked[0][0] == expected_action_type
    assert not any(name == expected_fn for name, _ in calls)


@pytest.mark.parametrize(
    "command,blocked_fn",
    [
        ("close that tab in the browser", "close_tab"),
        ("close the browser", "close_browser"),
        ("open browser", "open_managed_browser"),
    ],
)
def test_browser_fast_path_gate_error_fails_closed(monkeypatch, command, blocked_fn):
    agent, asked = _make_agent(monkeypatch, confirm_return=True)
    calls = _patch_browser(monkeypatch)

    def boom(*args, **kwargs):
        raise RuntimeError("gate boom")

    monkeypatch.setattr(safety_mod, "authorize_action", boom)

    resp = agent._browser_fast_path(command)

    assert resp is not None
    assert "stopped it" in resp.lower()
    assert asked == []
    assert not any(name == blocked_fn for name, _ in calls)
