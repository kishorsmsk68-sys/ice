"""
ice/skills/whatsapp/transport/baileys_proxy.py
─────────────────────────────────────────────
Direct Baileys Transport implementing WhatsAppTransport via the
Python-Baileys Node.js sidecar bridge.
"""

from __future__ import annotations

import asyncio
import time
from typing import Any, Dict, List, Optional
from loguru import logger

from ice.skills.whatsapp.transport.base import (
    WhatsAppTransport,
    WhatsAppTransportError,
    TransportOfflineError,
    TransportAuthError,
    TransportTimeoutError,
    TransportProtocolError,
    TransportEvent,
)
import ice.whatsapp_baileys as wb


class BaileysTransport(WhatsAppTransport):
    """
    Primary headless transport using the Baileys WebSocket sidecar.
    """

    def __init__(self, auto_start: bool = True):
        self._connected = False
        if auto_start:
            wb.start()

    async def connect(self) -> None:
        """Start sidecar and check connection."""
        wb.start()
        # Brief wait to see if already authenticated
        if wb.wait_for_ready(timeout=2.0):
            self._connected = True
            logger.info("[BaileysTransport] Connected to WhatsApp.")
        else:
            logger.info("[BaileysTransport] Started; waiting for authentication or QR scan.")

    async def disconnect(self) -> None:
        """Stop sidecar."""
        wb.stop()
        self._connected = False

    def is_connected(self) -> bool:
        if wb.is_connected():
            return True
        # Fast-fail (<50ms) if Node or registered Baileys auth is absent
        try:
            import json
            from pathlib import Path
            creds = Path(__file__).resolve().parents[4] / "baileys_sidecar" / "auth_info" / "creds.json"
            if not creds.exists():
                return False
            data = json.loads(creds.read_text(encoding="utf-8", errors="ignore"))
            if not data.get("registered", False):
                return False
        except Exception:
            return False
        return wb.is_connected()

    async def send_text(self, jid: str, text: str) -> str:
        """Send text message and return message ID."""
        if not wb.is_connected():
            raise TransportOfflineError("Baileys WhatsApp is not authenticated or connected")

        # Run synchronous bridge command in executor to not block event loop
        loop = asyncio.get_running_loop()
        res = await loop.run_in_executor(None, wb.send_message, jid, text)

        if not res.get("success"):
            err = res.get("error", "Unknown send failure")
            if "not connected" in err.lower():
                raise TransportOfflineError(err)
            raise WhatsAppTransportError(f"Baileys send_text failed: {err}")

        return str(res.get("message_id") or "baileys_sent")

    async def send_media(self, jid: str, media_path: str, caption: Optional[str] = None) -> str:
        """Send media file and return message ID."""
        if not wb.is_connected():
            raise TransportOfflineError("Baileys WhatsApp is not authenticated or connected")

        loop = asyncio.get_running_loop()
        res = await loop.run_in_executor(None, wb.send_media, jid, media_path, caption or "")

        if not res.get("success"):
            err = res.get("error", "Unknown media send failure")
            raise WhatsAppTransportError(f"Baileys send_media failed: {err}")

        return str(res.get("message_id") or "baileys_media_sent")

    async def send_voice_note(self, jid: str, audio_path: str = "", duration_s: float = 5.0) -> str:
        """Send voice note and return message ID."""
        if not wb.is_connected():
            raise TransportOfflineError("Baileys WhatsApp is not authenticated or connected")

        loop = asyncio.get_running_loop()
        res = await loop.run_in_executor(None, wb.send_voice_note, jid, audio_path, duration_s)

        if not res.get("success"):
            err = res.get("error", "Unknown voice note send failure")
            raise WhatsAppTransportError(f"Baileys send_voice_note failed: {err}")

        return str(res.get("message_id") or "baileys_voice_sent")

    async def react(self, message_id: str, reaction: str) -> bool:
        """React to a message with an emoji."""
        if not wb.is_connected():
            raise TransportOfflineError("Baileys WhatsApp is not authenticated or connected")

        loop = asyncio.get_running_loop()
        res = await loop.run_in_executor(None, wb.react, "", message_id, reaction)
        return bool(res.get("success", False))

    async def open_chat(self, jid: str) -> str:
        """No GUI window needed for headless Baileys; returns confirmed JID."""
        if not wb.is_connected():
            raise TransportOfflineError("Baileys WhatsApp is not authenticated or connected")
        return jid

    async def get_contact(self, jid: str) -> Dict[str, Any]:
        """Search contact details from sidecar."""
        loop = asyncio.get_running_loop()
        results = await loop.run_in_executor(None, wb.search_contacts, jid)
        if results:
            return results[0]
        return {"jid": jid, "name": jid.split("@")[0]}

    async def get_chat(self, chat_id: str) -> Dict[str, Any]:
        return {"chat_id": chat_id}

    async def get_message(self, message_id: str) -> Dict[str, Any]:
        return {"message_id": message_id}

    async def search_messages(self, query: str, filters: Optional[Dict[str, Any]] = None) -> List[Dict[str, Any]]:
        loop = asyncio.get_running_loop()
        results = await loop.run_in_executor(None, wb.search_contacts, query)
        return [{"query": query, "matches": results}]

    async def capabilities(self) -> Dict[str, Any]:
        connected = wb.is_connected()
        return {
            "send_text": connected,
            "send_media": connected,
            "send_voice_note": connected,
            "react": connected,
            "open_chat": connected,
            "search_messages": connected,
            "transport_type": "baileys",
        }

    async def health(self) -> str:
        if wb.is_connected():
            return "ok"
        status = wb.get_status()
        if status.get("connected"):
            return "ok"
        return "offline"
