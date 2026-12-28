"""
ice/skills/whatsapp/transport/composite.py
──────────────────────────────────────────
Tri-Tier Transport Dispatcher for WhatsApp.

Tiers:
  Tier 1: Baileys WebSocket sidecar (headless, instant, background, zero UI impact)
  Tier 2: Browser Web sidecar (Playwright Chromium, background, zero desktop input interference)
  Tier 3: Desktop Transport (PyAutoGUI / Windows desktop automation fallback)
"""

from __future__ import annotations

from typing import Any, Dict, List, Optional
from loguru import logger

from ice.skills.whatsapp.transport.base import (
    WhatsAppTransport,
    TransportResult,
    WhatsAppTransportError,
    TransportOfflineError,
)
from ice.skills.whatsapp.transport.baileys_proxy import BaileysTransport
from ice.skills.whatsapp.transport.browser import BrowserTransport
from ice.skills.whatsapp.transport.desktop import DesktopTransport


class CompositeWhatsAppTransport(WhatsAppTransport):
    """
    Intelligent tri-tier transport that prioritizes Baileys (Tier 1),
    falls back to Browser Web sidecar (Tier 2), and finally falls back to
    Windows Desktop automation (Tier 3) if lower tiers are offline or fail.
    """

    def __init__(
        self,
        baileys: Optional[BaileysTransport] = None,
        browser: Optional[BrowserTransport] = None,
        desktop: Optional[DesktopTransport] = None,
    ):
        self.baileys = baileys or BaileysTransport(auto_start=True)
        self.browser = browser or BrowserTransport(auto_start=False)
        self.desktop = desktop or DesktopTransport()

    def _is_available(self, transport: Any) -> bool:
        if transport is None:
            return False
        if hasattr(transport, "is_connected"):
            try:
                return bool(transport.is_connected())
            except Exception:
                return False
        if hasattr(transport, "is_available"):
            try:
                return bool(transport.is_available())
            except Exception:
                return False
        return True

    async def connect(self) -> None:
        try:
            await self.baileys.connect()
        except Exception as e:
            logger.debug(f"[CompositeTransport] Baileys connect note: {e}")
        try:
            await self.browser.connect()
        except Exception as e:
            logger.debug(f"[CompositeTransport] Browser connect note: {e}")
        try:
            await self.desktop.connect()
        except Exception as e:
            logger.debug(f"[CompositeTransport] Desktop connect note: {e}")

    async def disconnect(self) -> None:
        try:
            await self.baileys.disconnect()
        except Exception:
            pass
        try:
            await self.browser.disconnect()
        except Exception:
            pass
        try:
            await self.desktop.disconnect()
        except Exception:
            pass

    def active_transport_name(self) -> str:
        """Returns 'baileys' if Baileys is connected, 'browser' if Browser is connected, else 'desktop'."""
        if self._is_available(self.baileys):
            return "baileys"
        if self._is_available(self.browser):
            return "browser"
        return "desktop"

    async def send_text(self, jid: str, text: str) -> str:
        # Tier 1: Baileys
        if self._is_available(self.baileys):
            try:
                logger.info(f"[CompositeTransport] Dispatching text to '{jid}' via Baileys (Tier 1)...")
                return await self.baileys.send_text(jid, text)
            except Exception as e:
                logger.warning(f"[CompositeTransport] Baileys Tier 1 failed ({e}); falling back to Tier 2 (Browser)...")
        else:
            logger.info(f"[CompositeTransport] Baileys Tier 1 not available for '{jid}'...")

        # Tier 2: Browser Web
        if self._is_available(self.browser):
            try:
                logger.info(f"[CompositeTransport] Dispatching text to '{jid}' via Browser (Tier 2)...")
                return await self.browser.send_text(jid, text)
            except Exception as e:
                logger.warning(f"[CompositeTransport] Browser Tier 2 failed ({e}); falling back to Tier 3 (Desktop)...")
        else:
            logger.info(f"[CompositeTransport] Browser Tier 2 not available for '{jid}'...")

        # Tier 3: Desktop
        logger.info(f"[CompositeTransport] Dispatching text to '{jid}' via Desktop (Tier 3)...")
        try:
            return await self.desktop.send_text(jid, text)
        except Exception as desktop_err:
            # Cold-start fallback: if Browser Tier 2 wasn't connected yet, try auto-connecting it
            if self.browser is not None and not self._is_available(self.browser):
                logger.warning(f"[CompositeTransport] Desktop Tier 3 failed ({desktop_err}); attempting cold-start Browser Tier 2 fallback...")
                try:
                    await self.browser.connect()
                    if self._is_available(self.browser):
                        return await self.browser.send_text(jid, text)
                except Exception as browser_err:
                    logger.warning(f"[CompositeTransport] Cold-start Browser Tier 2 fallback failed: {browser_err}")
            raise desktop_err

    async def send_media(self, jid: str, media_path: str, caption: Optional[str] = None) -> str:
        # Tier 1: Baileys
        if self._is_available(self.baileys):
            try:
                logger.info(f"[CompositeTransport] Dispatching media to '{jid}' via Baileys (Tier 1)...")
                return await self.baileys.send_media(jid, media_path, caption)
            except Exception as e:
                logger.warning(f"[CompositeTransport] Baileys Tier 1 media failed ({e}); falling back to Tier 2 (Browser)...")

        # Tier 2: Browser Web (falls through if offline or unsupported)
        if self._is_available(self.browser):
            try:
                logger.info(f"[CompositeTransport] Dispatching media to '{jid}' via Browser (Tier 2)...")
                return await self.browser.send_media(jid, media_path, caption)
            except Exception as e:
                logger.warning(f"[CompositeTransport] Browser Tier 2 media failed ({e}); falling back to Tier 3 (Desktop)...")

        # Tier 3: Desktop
        logger.info(f"[CompositeTransport] Dispatching media to '{jid}' via Desktop (Tier 3)...")
        return await self.desktop.send_media(jid, media_path, caption)

    async def send_voice_note(self, jid: str, audio_path: str = "", duration_s: float = 5.0) -> str:
        # Tier 1: Baileys
        if self._is_available(self.baileys):
            try:
                logger.info(f"[CompositeTransport] Dispatching voice note to '{jid}' via Baileys (Tier 1)...")
                return await self.baileys.send_voice_note(jid, audio_path, duration_s)
            except Exception as e:
                logger.warning(f"[CompositeTransport] Baileys Tier 1 voice note failed ({e}); falling back to Desktop...")

        # Tier 3: Desktop (Browser sidecar does not record audio)
        logger.info(f"[CompositeTransport] Dispatching voice note to '{jid}' via Desktop (Tier 3)...")
        return await self.desktop.send_voice_note(jid, audio_path, duration_s)

    async def react(self, message_id: str, reaction: str) -> bool:
        if self._is_available(self.baileys):
            return await self.baileys.react(message_id, reaction)
        if self._is_available(self.browser):
            return await self.browser.react(message_id, reaction)
        return await self.desktop.react(message_id, reaction)

    async def open_chat(self, jid: str) -> str:
        if self._is_available(self.baileys):
            try:
                return await self.baileys.open_chat(jid)
            except Exception:
                pass
        if self._is_available(self.browser):
            try:
                return await self.browser.open_chat(jid)
            except Exception:
                pass
        # Tier 3: Desktop
        try:
            return await self.desktop.open_chat(jid)
        except Exception as desktop_err:
            if self.browser is not None and not self._is_available(self.browser):
                try:
                    await self.browser.connect()
                    if self._is_available(self.browser):
                        return await self.browser.open_chat(jid)
                except Exception:
                    pass
            raise desktop_err

    async def get_contact(self, jid: str) -> Dict[str, Any]:
        if self._is_available(self.baileys):
            return await self.baileys.get_contact(jid)
        if self._is_available(self.browser):
            return await self.browser.get_contact(jid)
        return await self.desktop.get_contact(jid)

    async def get_chat(self, chat_id: str) -> Dict[str, Any]:
        if self._is_available(self.baileys):
            return await self.baileys.get_chat(chat_id)
        if self._is_available(self.browser):
            return await self.browser.get_chat(chat_id)
        return await self.desktop.get_chat(chat_id)

    async def get_message(self, message_id: str) -> Dict[str, Any]:
        if self._is_available(self.baileys):
            return await self.baileys.get_message(message_id)
        if self._is_available(self.browser):
            return await self.browser.get_message(message_id)
        return await self.desktop.get_message(message_id)

    async def search_messages(self, query: str, filters: Optional[Dict[str, Any]] = None) -> List[Dict[str, Any]]:
        if self._is_available(self.baileys):
            return await self.baileys.search_messages(query, filters)
        if self._is_available(self.browser):
            return await self.browser.search_messages(query, filters)
        return await self.desktop.search_messages(query, filters)

    async def capabilities(self) -> Dict[str, Any]:
        caps = await self.desktop.capabilities()
        if self._is_available(self.browser):
            b_caps = await self.browser.capabilities()
            caps.update(b_caps)
        if self._is_available(self.baileys):
            baileys_caps = await self.baileys.capabilities()
            caps.update(baileys_caps)
        caps["active_tier"] = self.active_transport_name()
        return caps

    async def health(self) -> str:
        if self._is_available(self.baileys):
            return "ok (baileys)"
        if self._is_available(self.browser):
            b_health = await self.browser.health()
            if b_health == "ok":
                return "ok (browser_fallback)"
        d_health = await self.desktop.health()
        if d_health == "ok":
            return "ok (desktop_fallback)"
        return "offline"
