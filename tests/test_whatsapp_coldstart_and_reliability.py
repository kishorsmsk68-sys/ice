"""
tests/test_whatsapp_coldstart_and_reliability.py
──────────────────────────────────────────────
Comprehensive cold-start & high-latency reliability tests for WhatsApp:
  1. Closed app -> auto-launch -> splash/small window -> main window -> focus -> send
  2. Minimized window -> restore -> foreground verification -> send
  3. Desktop fail -> cold-start Browser Tier 2 auto-connect fallback -> send
  4. High-latency slow UI readiness (dynamic polling)
  5. Baileys fast-fail (<500ms) when unregistered/offline
  6. End-to-end WhatsAppKernel.execute_sync("SEND_TEXT", ...) on cold system
"""

import asyncio
import time
from unittest.mock import AsyncMock, MagicMock, patch
import pytest

import ice.whatsapp_desktop as desktop
from ice.skills.whatsapp.kernel import WhatsAppKernel
from ice.skills.whatsapp.transport.base import TransportOfflineError, TransportResult
from ice.skills.whatsapp.transport.baileys_proxy import BaileysTransport
from ice.skills.whatsapp.transport.browser import BrowserTransport
from ice.skills.whatsapp.transport.composite import CompositeWhatsAppTransport
from ice.skills.whatsapp.transport.desktop import DesktopTransport


def test_cold_start_closed_app_launches_ignores_splash_and_sends(monkeypatch):
    """Closed app -> AppsFolder launch -> ignores tiny splash -> focuses main window -> sends."""
    launch_calls = []
    monkeypatch.setattr(desktop, "_launch_whatsapp_process", lambda: launch_calls.append(True) or True)
    monkeypatch.setattr(desktop.time, "sleep", lambda _: None)

    # Simulate: 1st check (closed), 2nd (splash 100x100), 3rd (main window 1200x800)
    hwnd_seq = iter([None, 101, 202, 202])
    monkeypatch.setattr(desktop, "_find_whatsapp_hwnd", lambda: next(hwnd_seq, 202))
    monkeypatch.setattr(desktop, "_HAS_WIN32", True)

    fake_win32 = MagicMock()
    fake_win32.GetWindowRect.side_effect = lambda h: (0, 0, 100, 100) if h == 101 else (0, 0, 1200, 800)
    monkeypatch.setattr(desktop, "win32gui", fake_win32, raising=False)
    monkeypatch.setattr(desktop, "_focus_existing_whatsapp_window", lambda h: h == 202)
    monkeypatch.setattr(desktop, "_screenshot_and_ocr", lambda: "chats")

    assert desktop._focus_or_open_whatsapp(timeout=5.0) is True
    assert len(launch_calls) == 1


def test_minimized_window_restores_and_verifies_foreground(monkeypatch):
    """Minimized window -> SW_RESTORE -> GetForegroundWindow == hwnd verified."""
    monkeypatch.setattr(desktop, "_HAS_WIN32", True)
    monkeypatch.setattr(desktop.time, "sleep", lambda _: None)

    fake_win32 = MagicMock()
    fake_win32.IsIconic.return_value = True
    # 1st GetForegroundWindow != hwnd, 2nd == hwnd
    fg_seq = iter([999, 555, 555])
    fake_win32.GetForegroundWindow.side_effect = lambda: next(fg_seq, 555)
    monkeypatch.setattr(desktop, "win32gui", fake_win32, raising=False)

    fake_proc = MagicMock()
    fake_proc.GetCurrentThreadId.return_value = 10
    fake_proc.GetWindowThreadProcessId.return_value = (20, 1234)
    monkeypatch.setattr(desktop, "win32process", fake_proc, raising=False)
    monkeypatch.setattr(desktop, "win32con", MagicMock(SW_RESTORE=9, SW_SHOW=5), raising=False)

    assert desktop._force_foreground_win32(555) is True
    fake_win32.ShowWindow.assert_any_call(555, 9)


def test_high_latency_dynamic_polling_succeeds(monkeypatch):
    """_poll_until tolerates slow UI readiness across multiple attempts."""
    monkeypatch.setattr(desktop.time, "sleep", lambda _: None)
    attempts = {"n": 0}

    def slow_ready():
        attempts["n"] += 1
        return "ready" if attempts["n"] >= 4 else None

    assert desktop._poll_until(slow_ready, timeout=5.0, initial_interval=0.1) == "ready"
    assert attempts["n"] == 4


def test_desktop_fail_triggers_coldstart_browser_fallback():
    """When Desktop Tier 3 fails on cold start, CompositeWhatsAppTransport auto-connects Browser Tier 2."""
    baileys = BaileysTransport(auto_start=False)
    browser = BrowserTransport(auto_start=False)
    desktop_tr = MagicMock(spec=DesktopTransport)

    async def fail_desktop(jid, text):
        raise TransportOfflineError("WhatsApp Desktop not installed")

    desktop_tr.send_text = fail_desktop

    state = {"connected": False}

    async def mock_connect():
        state["connected"] = True

    browser.connect = mock_connect
    browser.is_connected = lambda: state["connected"]

    async def mock_browser_send(jid, text):
        return TransportResult("browser-coldstart-1", success=True, transport_name="browser")

    browser.send_text = mock_browser_send

    composite = CompositeWhatsAppTransport(baileys=baileys, browser=browser, desktop=desktop_tr)
    with patch.object(baileys, "is_connected", return_value=False):
        res = asyncio.run(composite.send_text("Alice", "hello cold start"))
        assert res == "browser-coldstart-1"
        assert state["connected"] is True


def test_baileys_fast_fail_under_500ms_when_unregistered():
    """BaileysTransport.is_connected() must fail fast (<500ms) when unregistered."""
    transport = BaileysTransport(auto_start=False)
    t0 = time.monotonic()
    with patch("ice.whatsapp_baileys.is_connected", return_value=False):
        connected = transport.is_connected()
    elapsed = time.monotonic() - t0
    assert connected is False
    assert elapsed < 0.5


def test_kernel_execute_sync_coldstart_sends_without_prior_open(tmp_path):
    """WhatsAppKernel.execute_sync('SEND_TEXT', ...) succeeds on cold system without prior open."""
    tmp_path.mkdir(parents=True, exist_ok=True)
    mock_desktop = MagicMock(spec=DesktopTransport)

    async def cold_desktop_send(jid, text):
        return TransportResult("cold-desktop-msg-1", success=True, transport_name="desktop")

    mock_desktop.send_text = cold_desktop_send
    baileys = BaileysTransport(auto_start=False)
    browser = BrowserTransport(auto_start=False)
    composite = CompositeWhatsAppTransport(baileys=baileys, browser=browser, desktop=mock_desktop)

    kernel = WhatsAppKernel(str(tmp_path / "coldstart.db"), transport=composite)
    with patch.object(baileys, "is_connected", return_value=False), \
         patch.object(browser, "is_connected", return_value=False):
        res = kernel.execute_sync("SEND_TEXT", target="Mom", message="I reached safely")

    assert res.success is True
    assert res.operation_id != ""
