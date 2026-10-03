"""
Browser Transport fallback.

This is NOT the primary transport. Use BaileysTransport. This exists only as a degraded fallback 
when the Node.js service is unavailable. Browser automation should NOT run continuously on 
resource-constrained hardware.
"""
from typing import Dict, Any, List, Optional
import logging
from ice.skills.whatsapp.transport.base import WhatsAppTransport

logger = logging.getLogger(__name__)

class BrowserTransport(WhatsAppTransport):
    """
    Browser-based fallback transport using Playwright.
    """
    
    def __init__(self):
        logger.warning("Initializing BrowserTransport. This is a degraded fallback.")
        self._connected = False
        
    async def connect(self) -> None:
        self._connected = True
        logger.info("BrowserTransport 'connected'")
        
    async def disconnect(self) -> None:
        self._connected = False
        logger.info("BrowserTransport disconnected")
        
    async def send_text(self, jid: str, text: str) -> str:
        logger.warning("BrowserTransport send_text not fully implemented")
        return "browser_mock_msg_id"
        
    async def send_media(self, jid: str, media_path: str, caption: Optional[str] = None) -> str:
        logger.warning("BrowserTransport send_media not fully implemented")
        return "browser_mock_media_id"
        
    async def react(self, message_id: str, reaction: str) -> bool:
        return False
        
    async def get_contact(self, jid: str) -> Dict[str, Any]:
        return {}
        
    async def get_chat(self, chat_id: str) -> Dict[str, Any]:
        return {}
        
    async def get_message(self, message_id: str) -> Dict[str, Any]:
        return {}
        
    async def search_messages(self, query: str, filters: Optional[Dict[str, Any]] = None) -> List[Dict[str, Any]]:
        return []
        
    async def capabilities(self) -> Dict[str, Any]:
        return {
            "send_text": "EXPERIMENTAL",
            "send_media": "TESTING",
            "react": "EXPERIMENTAL"
        }
        
    async def health(self) -> str:
        return "ok" if self._connected else "offline"
