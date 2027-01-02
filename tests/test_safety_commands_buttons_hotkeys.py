"""Real SafetyGate tests (no mocks) for power commands, destructive buttons, hotkeys, and harmless queries."""

from __future__ import annotations

import pytest

from ice.kernel.models import ActionOrigin, KernelAction, RiskTier
from ice.kernel.safety import SafetyGate


@pytest.mark.parametrize(
    "action_type,params",
    [
        ("run_command", {"command": "shutdown /s /t 0"}),
        ("run_powershell", {"command": "Restart-Computer -Force"}),
        ("run_powershell", {"script": "Stop-Computer"}),
        ("run_shell", {"cmd": "shutdown -r now"}),
        ("type", {"text": "shutdown /s /t 0"}),
        ("type", {"text": "Restart-Computer"}),
        ("type", {"text": "Stop-Computer -Force"}),
        ("type_text", {"text": "shutdown /r"}),
        ("type", {"text": "shutdown.exe /s /t 0"}),
        ("type", {"text": "shutdown.exe /r /t 5"}),
        ("type", {"text": "cmd /c shutdown /s /t 0"}),
        ("type", {"text": "cmd.exe /c shutdown.exe /r"}),
        ("type", {"text": "cmd /c echo hi && shutdown /s"}),
    ],
)
def test_power_commands_require_confirmation(action_type, params):
    gate = SafetyGate()
    action = KernelAction(action_type=action_type, params=params, origin=ActionOrigin.USER)
    verdict = gate.evaluate(action, transcript="", screen_text="")
    assert verdict.allow is False
    assert verdict.needs_confirm is True
    assert verdict.risk == RiskTier.DESTRUCTIVE


@pytest.mark.parametrize(
    "action_type,params",
    [
        ("click", {"name": "Shut down"}),
        ("click_by_role", {"label": "Restart"}),
        ("click_by_text", {"text": "Close without saving"}),
        ("click", {"name": "Close without saving"}),
        ("double_click", {"label": "Shut down"}),
    ],
)
def test_destructive_dialog_buttons_require_confirmation(action_type, params):
    gate = SafetyGate()
    action = KernelAction(action_type=action_type, params=params, origin=ActionOrigin.USER)
    verdict = gate.evaluate(action, transcript="", screen_text="")
    assert verdict.allow is False
    assert verdict.needs_confirm is True
    assert verdict.risk == RiskTier.DESTRUCTIVE


@pytest.mark.parametrize(
    "raw_keys",
    [
        ["ctrl", "w"],
        ["Control", "W"],
        "ctrl+w",
        ["ctrl", "f4"],
        "ctrl+f4",
        ["alt", "f4"],
        "alt+f4",
        ["ctrl", "shift", "w"],
    ],
)
def test_destructive_hotkeys_match_shortcut_risk_and_confirm(raw_keys):
    gate = SafetyGate()
    action = KernelAction(action_type="hotkey", params={"keys": raw_keys}, origin=ActionOrigin.USER)
    verdict = gate.evaluate(action, transcript="", screen_text="")
    assert verdict.allow is False
    assert verdict.needs_confirm is True
    assert verdict.risk == RiskTier.DESTRUCTIVE


@pytest.mark.parametrize(
    "action_type,params",
    [
        ("search_web", {"query": "how to use shutdown in windows"}),
        ("search_web", {"query": "Restart-Computer powershell docs"}),
        ("search_web", {"query": "Stop-Computer vs shutdown"}),
        ("search_web", {"query": "why does close without saving appear"}),
        ("open_url", {"url": "https://example.com/shutdown-guide"}),
        ("type", {"text": "how do i run shutdown in windows"}),
        ("type", {"text": "what does Close without saving mean"}),
        ("hotkey", {"keys": ["ctrl", "t"]}),
        ("hotkey", {"keys": ["ctrl", "c"]}),
        ("hotkey", {"keys": ["ctrl", "s"]}),
        ("hotkey", {"keys": ["f5"]}),
    ],
)
def test_ordinary_queries_and_safe_hotkeys_do_not_confirm(action_type, params):
    gate = SafetyGate()
    action = KernelAction(action_type=action_type, params=params, origin=ActionOrigin.USER)
    verdict = gate.evaluate(action, transcript=str(params), screen_text="")
    assert verdict.allow is True
    assert verdict.needs_confirm is False
