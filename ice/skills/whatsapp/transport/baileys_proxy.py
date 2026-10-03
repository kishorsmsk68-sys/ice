"""
Baileys Proxy Transport.

Communicates with a local Node.js Baileys service via HTTP on localhost.
"""
import asyncio
import logging
from typing import Dict, Any, List, Optional
import aiohttp
import time
import random

from ice.skills.whatsapp.transport.base import (
    WhatsAppTransport, WhatsAppTransportError, TransportOfflineError,
    TransportAuthError, TransportTimeoutError, TransportProtocolError,
    TransportEvent
)

logger = logging.getLogger(__name__)

class BaileysTransport(WhatsAppTransport):
    """
    Primary transport using a local Node.js Baileys service.
    """
    def __init__(self, port: int = 3001, host: str = "http://127.0.0.1"):
        self.base_url = f"{host}:{port}"
        self.session: Optional[aiohttp.ClientSession] = None
        self._connected = False
        
    async def _request(self, method: str, endpoint: str, **kwargs) -> Any:
        if not self.session:
            raise TransportOfflineError("Not connected")
        url = f"{self.base_url}{endpoint}"
        try:
            async with self.session.request(method, url, **kwargs) as response:
                if response.status == 401:
                    raise TransportAuthError("Authentication failed")
                if response.status >= 500:
                    raise TransportProtocolError(f"Server error: {response.status}")
                if response.status != 200:
                    raise TransportProtocolError(f"HTTP error {response.status}")
                return await response.json()
        except aiohttp.ClientError as e:
            raise TransportOfflineError(f"Request failed: {e}")
        except asyncio.TimeoutError:
            raise TransportTimeoutError("Request timed out")

    async def connect(self) -> None:
        """Connect with bounded exponential backoff and jitter."""
        if self.session:
            return
            
        self.session = aiohttp.ClientSession(timeout=aiohttp.ClientTimeout(total=30))
        
        backoffs = [1, 2, 4, 8, 16, 30, 60]
        max_backoff = 60
        attempt = 0
        
        while True:
            try:
                health = await self.health()
                if health == "ok":
                    self._connected = True
                    logger.info("Connected to Baileys service.")
                    return
            except Exception as e:
                logger.warning(f"Connection attempt {attempt + 1} failed: {e}")
                
            delay = backoffs[min(attempt, len(backoffs) - 1)]
            jitter = random.uniform(0, 0.1 * delay)
            await asyncio.sleep(delay + jitter)
            attempt += 1

    async def disconnect(self) -> None:
        if self.session:
            await self.session.close()
            self.session = None
        self._connected = False

    async def send_text(self, jid: str, text: str) -> str:
        data = {"jid": jid, "text": text}
        res = await self._request("POST", "/send-text", json=data)
        return res.get("message_id", "")

    async def send_media(self, jid: str, media_path: str, caption: Optional[str] = None) -> str:
        data = {"jid": jid, "media_path": media_path, "caption": caption}
        res = await self._request("POST", "/send-media", json=data)
        return res.get("message_id", "")

    async def react(self, message_id: str, reaction: str) -> bool:
        data = {"message_id": message_id, "reaction": reaction}
        res = await self._request("POST", "/react", json=data)
        return res.get("success", False)

    async def get_contact(self, jid: str) -> Dict[str, Any]:
        return await self._request("GET", f"/contact/{jid}")

    async def get_chat(self, chat_id: str) -> Dict[str, Any]:
        return await self._request("GET", f"/chat/{chat_id}")

    async def get_message(self, message_id: str) -> Dict[str, Any]:
        return await self._request("GET", f"/message/{message_id}")

    async def search_messages(self, query: str, filters: Optional[Dict[str, Any]] = None) -> List[Dict[str, Any]]:
        params = {"query": query}
        if filters:
            params.update(filters)
        res = await self._request("GET", "/search", params=params)
        return res.get("results", [])

    async def capabilities(self) -> Dict[str, Any]:
        return await self._request("GET", "/capabilities")

    async def health(self) -> str:
        try:
            res = await self._request("GET", "/health")
            return res.get("status", "unknown")
        except Exception:
            return "offline"
            
    async def listen_events(self):
        """Listen to SSE events."""
        if not self.session:
            raise TransportOfflineError("Not connected")
            
        url = f"{self.base_url}/events"
        try:
            async with self.session.get(url, headers={'Accept': 'text/event-stream'}) as response:
                async for line in response.content:
                    line = line.decode('utf-8').strip()
                    if line.startswith('data: '):
                        # Simple mock parser
                        import json
                        data = json.loads(line[6:])
                        yield TransportEvent(
                            raw_type=data.get("type", "unknown"),
                            raw_data=data.get("payload", {}),
                            timestamp=time.time()
                        )
        except Exception as e:
            logger.error(f"Event stream error: {e}")
