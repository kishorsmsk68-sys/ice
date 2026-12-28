"""
tests/test_whatsapp_baileys_transport.py
────────────────────────────────────────
Unit tests for Baileys transport, Browser transport, and Tri-Tier CompositeWhatsAppTransport.
"""

import asyncio
from unittest.mock import MagicMock, patch
import pytest

from ice.skills.whatsapp.transport.base import TransportOfflineError, TransportResult, WhatsAppTransportError
from ice.skills.whatsapp.transport.baileys_proxy import BaileysTransport
from ice.skills.whatsapp.transport.browser import BrowserTransport
from ice.skills.whatsapp.transport.desktop import DesktopTransport
from ice.skills.whatsapp.transport.composite import CompositeWhatsAppTransport
from ice.skills.whatsapp.kernel import WhatsAppKernel
from ice.app_skills.whatsapp import _extract_contact, get_plan


def test_transport_result_attributes_and_string_compatibility():
    res = TransportResult("msg-12345", success=True, transport_name="browser")
    assert isinstance(res, str)
    assert res == "msg-12345"
    assert str(res) == "msg-12345"
    assert res.success is True
    assert res.message_id == "msg-12345"
    assert res.transport_name == "browser"
    assert res.error is None


def test_baileys_offline_raises_error():
    transport = BaileysTransport(auto_start=False)
    with patch("ice.whatsapp_baileys.is_connected", return_value=False):
        assert transport.is_connected() is False
        with pytest.raises(TransportOfflineError):
            asyncio.run(transport.send_text("1234567890", "hello"))


def test_baileys_connected_sends_successfully():
    transport = BaileysTransport(auto_start=False)
    with patch("ice.whatsapp_baileys.is_connected", return_value=True), \
         patch("ice.whatsapp_baileys.send_message", return_value={"success": True, "message_id": "msg-xyz", "jid": "12345@s.whatsapp.net"}):
        
        msg_id = asyncio.run(transport.send_text("12345", "hello"))
        assert msg_id == "msg-xyz"


def test_browser_transport_offline_raises_error():
    transport = BrowserTransport(auto_start=False)
    with patch("ice.whatsapp_web.is_logged_in", return_value=False):
        assert transport.is_connected() is False
        with pytest.raises(TransportOfflineError):
            asyncio.run(transport.send_text("Alice", "hello"))


def test_browser_transport_connected_sends_successfully():
    transport = BrowserTransport(auto_start=False)
    transport._connected = True
    with patch("ice.whatsapp_web.is_logged_in", return_value=True), \
         patch("ice.whatsapp_web.send_message", return_value=True):
        
        msg_id = asyncio.run(transport.send_text("Alice", "hello"))
        assert isinstance(msg_id, TransportResult)
        assert msg_id.startswith("browser_")
        assert msg_id.success is True
        assert msg_id.transport_name == "browser"


def test_composite_transport_prioritizes_baileys_when_connected():
    mock_desktop = MagicMock(spec=DesktopTransport)
    mock_browser = MagicMock(spec=BrowserTransport)
    baileys = BaileysTransport(auto_start=False)
    composite = CompositeWhatsAppTransport(baileys=baileys, browser=mock_browser, desktop=mock_desktop)

    async def mock_baileys_send(jid, text):
        return "baileys-tier1-id"
    baileys.send_text = mock_baileys_send

    with patch.object(baileys, "is_connected", return_value=True):
        assert composite.active_transport_name() == "baileys"
        msg_id = asyncio.run(composite.send_text("Alice", "hi"))
        assert msg_id == "baileys-tier1-id"


def test_composite_transport_falls_back_to_browser_tier2_when_baileys_offline():
    mock_desktop = MagicMock(spec=DesktopTransport)
    mock_browser = MagicMock(spec=BrowserTransport)
    mock_browser.is_connected.return_value = True

    async def mock_browser_send(jid, text):
        return TransportResult("browser-tier2-id", success=True, transport_name="browser")
    mock_browser.send_text = mock_browser_send

    baileys = BaileysTransport(auto_start=False)
    composite = CompositeWhatsAppTransport(baileys=baileys, browser=mock_browser, desktop=mock_desktop)

    with patch.object(baileys, "is_connected", return_value=False):
        assert composite.active_transport_name() == "browser"
        msg_id = asyncio.run(composite.send_text("Alice", "hi"))
        assert msg_id == "browser-tier2-id"


def test_composite_transport_falls_back_to_browser_tier2_when_baileys_errors():
    mock_desktop = MagicMock(spec=DesktopTransport)
    mock_browser = MagicMock(spec=BrowserTransport)
    mock_browser.is_connected.return_value = True

    async def mock_browser_send(jid, text):
        return TransportResult("browser-recovered-id", success=True, transport_name="browser")
    mock_browser.send_text = mock_browser_send

    baileys = BaileysTransport(auto_start=False)
    composite = CompositeWhatsAppTransport(baileys=baileys, browser=mock_browser, desktop=mock_desktop)

    async def fail_baileys(jid, text):
        raise RuntimeError("baileys network glitch")
    baileys.send_text = fail_baileys

    with patch.object(baileys, "is_connected", return_value=True):
        msg_id = asyncio.run(composite.send_text("Alice", "hi"))
        assert msg_id == "browser-recovered-id"


def test_composite_transport_falls_back_to_desktop_tier3_when_baileys_and_browser_offline():
    mock_desktop = MagicMock(spec=DesktopTransport)
    async def mock_desktop_send(jid, text):
        return TransportResult("desktop-fallback-id", success=True, transport_name="desktop")
    mock_desktop.send_text = mock_desktop_send

    baileys = BaileysTransport(auto_start=False)
    browser = BrowserTransport(auto_start=False)
    composite = CompositeWhatsAppTransport(baileys=baileys, browser=browser, desktop=mock_desktop)

    with patch.object(baileys, "is_connected", return_value=False), \
         patch.object(browser, "is_connected", return_value=False):
        assert composite.active_transport_name() == "desktop"
        msg_id = asyncio.run(composite.send_text("Alice", "hi"))
        assert msg_id == "desktop-fallback-id"


def test_composite_transport_falls_back_to_desktop_tier3_when_browser_errors():
    mock_desktop = MagicMock(spec=DesktopTransport)
    async def mock_desktop_send(jid, text):
        return TransportResult("desktop-tier3-final", success=True, transport_name="desktop")
    mock_desktop.send_text = mock_desktop_send

    mock_browser = MagicMock(spec=BrowserTransport)
    mock_browser.is_connected.return_value = True
    async def fail_browser(jid, text):
        raise WhatsAppTransportError("Playwright session terminated")
    mock_browser.send_text = fail_browser

    baileys = BaileysTransport(auto_start=False)
    composite = CompositeWhatsAppTransport(baileys=baileys, browser=mock_browser, desktop=mock_desktop)

    with patch.object(baileys, "is_connected", return_value=False):
        msg_id = asyncio.run(composite.send_text("Alice", "hi"))
        assert msg_id == "desktop-tier3-final"


def test_composite_transport_health_cascade():
    mock_baileys = MagicMock(spec=BaileysTransport)
    mock_browser = MagicMock(spec=BrowserTransport)
    mock_desktop = MagicMock(spec=DesktopTransport)

    composite = CompositeWhatsAppTransport(baileys=mock_baileys, browser=mock_browser, desktop=mock_desktop)

    # 1. Baileys connected -> ok (baileys)
    mock_baileys.is_connected.return_value = True
    assert asyncio.run(composite.health()) == "ok (baileys)"

    # 2. Baileys offline, Browser connected -> ok (browser_fallback)
    mock_baileys.is_connected.return_value = False
    mock_browser.is_connected.return_value = True
    async def mock_browser_health():
        return "ok"
    mock_browser.health = mock_browser_health
    assert asyncio.run(composite.health()) == "ok (browser_fallback)"

    # 3. Baileys offline, Browser offline, Desktop ok -> ok (desktop_fallback)
    mock_browser.is_connected.return_value = False
    async def mock_desktop_health():
        return "ok"
    mock_desktop.health = mock_desktop_health
    assert asyncio.run(composite.health()) == "ok (desktop_fallback)"

    # 4. All offline -> offline
    async def mock_desktop_offline():
        return "offline"
    mock_desktop.health = mock_desktop_offline
    assert asyncio.run(composite.health()) == "offline"


def test_kernel_with_composite_transport(tmp_path):
    tmp_path.mkdir(parents=True, exist_ok=True)
    
    mock_transport = MagicMock()
    async def mock_send(recipient, text):
        return "kernel-test-id-123"
    mock_transport.send_text = mock_send

    kernel = WhatsAppKernel(str(tmp_path / "whatsapp.db"), transport=mock_transport)
    result = kernel.execute_sync("SEND_TEXT", "Ada", "hello from test")
    
    assert result.success is True
    assert result.operation_id != ""


def test_phone_number_extraction_with_country_code():
    contact = _extract_contact("send whatsapp to +919876543210 saying meeting at 5")
    assert contact == "+919876543210"

    plan = get_plan("send a message on whatsapp to +14155552671 saying see you tomorrow")
    assert plan is not None
    assert plan[0]["skill"] == "whatsapp"
    assert plan[0]["skill_params"]["contact"] == "+14155552671"
    assert plan[0]["skill_params"]["message"] == "see you tomorrow"
