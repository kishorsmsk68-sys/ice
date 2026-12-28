"""
ice/skills/whatsapp/transport/browser.py
────────────────────────────────────────
Browser Transport (Tier 2 Fallback) wrapping ice.whatsapp_web.

Connects to the WhatsApp Web sidecar process to provide background, headless
browser-based messaging when Baileys is offline, without stealing OS focus.
"""

from __future__ import annotations

import asyncio
import uuid
import logging
from typing import Dict, Any, List, Optional

from ice.skills.whatsapp.transport.base import (
    WhatsAppTransport,
    TransportResult,
    WhatsAppTransportError,
    TransportOfflineError,
)
import ice.whatsapp_web as whatsapp_web

logger = logging.getLogger(__name__)


class BrowserTransport(WhatsAppTransport):
    """
    Browser-based Tier 2 fallback transport using Playwright / whatsapp_web sidecar.
    """

    def __init__(self, auto_start: bool = False):
        self._connected = False
        self._auto_start = auto_start
        if auto_start:
            self._connected = True

    async def connect(self) -> None:
        self._connected = True
        loop = asyncio.get_running_loop()
        try:
            logged_in = await loop.run_in_executor(None, whatsapp_web.is_logged_in)
            if logged_in:
                logger.info("[BrowserTransport] Connected and logged in to WhatsApp Web.")
            else:
                logger.info("[BrowserTransport] WhatsApp Web started; waiting for login.")
        except Exception as e:
            logger.debug(f"[BrowserTransport] Connect check note: {e}")

    async def disconnect(self) -> None:
        self._connected = False
        try:
            whatsapp_web.stop()
        except Exception:
            pass
        logger.info("[BrowserTransport] Disconnected.")

    def is_connected(self) -> bool:
        if not self._connected and not self._auto_start:
            return False
        try:
            return bool(whatsapp_web.is_logged_in())
        except Exception:
            return False

    def is_available(self) -> bool:
        return self.is_connected()

    async def send_text(self, jid: str, text: str) -> TransportResult:
        if not self.is_connected():
            raise TransportOfflineError("Browser WhatsApp is not logged in or connected")

        contact = jid.split('@')[0] if '@' in jid else jid
        loop = asyncio.get_running_loop()
        try:
            success = await loop.run_in_executor(None, whatsapp_web.send_message, contact, text)
        except Exception as e:
            raise WhatsAppTransportError(f"BrowserTransport error sending to {contact}: {e}") from e

        if not success:
            raise WhatsAppTransportError(f"BrowserTransport failed to send message to {contact}")

        msg_id = f"browser_{uuid.uuid4().hex[:12]}"
        return TransportResult(msg_id, success=True, transport_name="browser")

    async def send_media(self, jid: str, media_path: str, caption: Optional[str] = None) -> TransportResult:
        # Browser sidecar does not support file attachments; trigger cascade to Tier 3
        raise TransportOfflineError("Browser transport does not support media; fallback to Desktop required")

    async def open_chat(self, jid: str) -> str:
        if not self.is_connected():
            raise TransportOfflineError("Browser WhatsApp is not logged in or connected")

        contact = jid.split('@')[0] if '@' in jid else jid
        loop = asyncio.get_running_loop()
        try:
            success = await loop.run_in_executor(None, whatsapp_web.open_chat, contact)
        except Exception as e:
            raise WhatsAppTransportError(f"BrowserTransport error opening chat with {contact}: {e}") from e

        if not success:
            raise WhatsAppTransportError(f"BrowserTransport failed to open chat with {contact}")

        return f"browser_chat_{uuid.uuid4().hex[:12]}"

    async def react(self, message_id: str, reaction: str) -> bool:
        return False

    async def get_contact(self, jid: str) -> Dict[str, Any]:
        return {"jid": jid, "name": jid.split('@')[0] if '@' in jid else jid}

    async def get_chat(self, chat_id: str) -> Dict[str, Any]:
        return {"chat_id": chat_id}

    async def get_message(self, message_id: str) -> Dict[str, Any]:
        return {"message_id": message_id}

    async def search_messages(self, query: str, filters: Optional[Dict[str, Any]] = None) -> List[Dict[str, Any]]:
        return []

    async def capabilities(self) -> Dict[str, Any]:
        connected = self.is_connected()
        return {
            "send_text": connected,
            "send_media": False,
            "open_chat": connected,
            "transport_type": "browser",
        }

    async def health(self) -> str:
        return "ok" if self.is_connected() else "offline"
