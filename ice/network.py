"""
ice/network.py
──────────────
Multi-Device Orchestration (Phase 4).
Handles mDNS LAN discovery and WebSocket-based task relaying.

The network operates on a Deskflow-like client-server topology:
1. One device acts as the Coordinator (WebSocket Server + mDNS Broadcaster).
2. Other devices act as Nodes (WebSocket Clients + mDNS Listeners).
3. The Coordinator maintains a Device Registry and routes task handoffs.
"""

from __future__ import annotations

import asyncio
import hmac
import json
import os
import socket
import threading
from typing import Any, Callable

import websockets
from loguru import logger
from zeroconf import ServiceBrowser, ServiceInfo, Zeroconf

_MDNS_TYPE = "_iceai._tcp.local."


# ── mDNS Discovery ────────────────────────────────────────────────────────────

class CoordinatorDiscoverer:
    """Listens for the Ice AI Coordinator on the local network."""
    
    def __init__(self):
        self.coordinator_address: tuple[str, int] | None = None
        self._zeroconf = Zeroconf()
        self._browser = ServiceBrowser(self._zeroconf, _MDNS_TYPE, self)
        self._found_event = threading.Event()

    def update_service(self, zc: Zeroconf, type_: str, name: str) -> None:
        info = zc.get_service_info(type_, name)
        if info and info.addresses:
            ip = socket.inet_ntoa(info.addresses[0])
            port = info.port
            logger.info(f"[Network] Found Coordinator via mDNS at {ip}:{port}")
            self.coordinator_address = (ip, port)
            self._found_event.set()

    def remove_service(self, zc: Zeroconf, type_: str, name: str) -> None:
        logger.warning("[Network] Coordinator went offline.")
        self.coordinator_address = None
        self._found_event.clear()

    def add_service(self, zc: Zeroconf, type_: str, name: str) -> None:
        self.update_service(zc, type_, name)

    def wait_for_coordinator(self, timeout: float = 5.0) -> tuple[str, int] | None:
        self._found_event.wait(timeout)
        return self.coordinator_address

    def close(self):
        self._zeroconf.close()


def broadcast_coordinator(port: int) -> Zeroconf:
    """Announce this device as the Coordinator on the LAN."""
    ip = socket.gethostbyname(socket.gethostname())
    info = ServiceInfo(
        _MDNS_TYPE,
        "IceCoordinator._iceai._tcp.local.",
        addresses=[socket.inet_aton(ip)],
        port=port,
        properties={"version": "0.1.0"},
        server="ice.local.",
    )
    zc = Zeroconf()
    zc.register_service(info)
    logger.info(f"[Network] Broadcasting Coordinator role on {ip}:{port} (mDNS)")
    return zc


# ── WebSocket Server (Coordinator) ────────────────────────────────────────────

class NetworkCoordinator:
    """Central relay node. Tracks active devices and routes state handoffs."""
    
    def __init__(self, port: int = 8765, shared_secret: str | None = None):
        self.port = port
        self.shared_secret = (
            shared_secret
            if shared_secret is not None
            else os.environ.get("ICE_COORDINATOR_SECRET", "")
        )
        self.registry: dict[str, Any] = {}
        self.active_device_id: str | None = None
        self._loop = asyncio.new_event_loop()
        self._thread = threading.Thread(target=self._run_loop, daemon=True)
        self._zc: Zeroconf | None = None

    def _is_authorized(self, provided: Any) -> bool:
        if not self.shared_secret or not isinstance(provided, str) or not provided:
            return False
        return hmac.compare_digest(provided, self.shared_secret)

    def start(self):
        self._zc = broadcast_coordinator(self.port)
        self._thread.start()

    def _run_loop(self):
        asyncio.set_event_loop(self._loop)
        start_server = websockets.serve(self._handle_client, "0.0.0.0", self.port)
        self._loop.run_until_complete(start_server)
        self._loop.run_forever()

    async def _handle_client(self, websocket, path=None):
        device_id = None
        authenticated = False
        try:
            async for message in websocket:
                data = json.loads(message)
                msg_type = data.get("type")

                if msg_type == "register":
                    if not self._is_authorized(data.get("secret")):
                        logger.warning("[Coordinator] Rejected unauthorized register attempt.")
                        await websocket.send(json.dumps({"type": "error", "error": "unauthorized"}))
                        await websocket.close(code=1008, reason="Unauthorized")
                        return
                    authenticated = True
                    device_id = data["device_id"]
                    self.registry[device_id] = websocket
                    logger.info(f"[Coordinator] Device registered: {device_id}")

                    # If first device, make it active
                    if not self.active_device_id:
                        self.active_device_id = device_id
                        await self._send(device_id, {"type": "activate"})

                elif msg_type == "handoff":
                    if not authenticated or not self._is_authorized(data.get("secret")):
                        logger.warning("[Coordinator] Rejected unauthorized handoff attempt.")
                        await websocket.send(json.dumps({"type": "error", "error": "unauthorized"}))
                        await websocket.close(code=1008, reason="Unauthorized")
                        return
                    target = data.get("target_id")
                    if target in self.registry:
                        logger.info(f"[Coordinator] Handoff {device_id} -> {target}")
                        # Deactivate old
                        await self._send(self.active_device_id, {"type": "deactivate"})
                        # Activate new and pass context
                        self.active_device_id = target
                        await self._send(target, {
                            "type": "activate",
                            "task_stack": data.get("task_stack", [])
                        })
                    else:
                        logger.warning(f"[Coordinator] Handoff failed: target {target} not found")

        except websockets.ConnectionClosed:
            pass
        finally:
            if device_id and device_id in self.registry:
                del self.registry[device_id]
                logger.info(f"[Coordinator] Device disconnected: {device_id}")

    async def _send(self, device_id: str, data: dict):
        if device_id in self.registry:
            await self.registry[device_id].send(json.dumps(data))


# ── WebSocket Client (Node) ───────────────────────────────────────────────────

class NetworkNode:
    """Agent node that connects to the Coordinator."""
    
    def __init__(
        self,
        device_id: str,
        on_activate: Callable,
        on_deactivate: Callable,
        shared_secret: str | None = None,
    ):
        self.device_id = device_id
        self.on_activate = on_activate
        self.on_deactivate = on_deactivate
        self.shared_secret = (
            shared_secret
            if shared_secret is not None
            else os.environ.get("ICE_COORDINATOR_SECRET", "")
        )
        self.ws = None
        self._loop = asyncio.new_event_loop()
        self._thread = threading.Thread(target=self._run_loop, daemon=True)
        self._is_active = False

    def start(self, ip: str, port: int):
        self._thread.start()
        asyncio.run_coroutine_threadsafe(self._connect(ip, port), self._loop)

    def _run_loop(self):
        asyncio.set_event_loop(self._loop)
        self._loop.run_forever()

    async def _connect(self, ip: str, port: int):
        uri = f"ws://{ip}:{port}"
        try:
            async with websockets.connect(uri) as websocket:
                self.ws = websocket
                logger.success(f"[{self.device_id}] Connected to Coordinator at {uri}")
                
                # Register
                await websocket.send(json.dumps({
                    "type": "register",
                    "device_id": self.device_id,
                    "secret": self.shared_secret,
                }))
                
                # Listen for commands
                async for message in websocket:
                    data = json.loads(message)
                    msg_type = data.get("type")
                    
                    if msg_type == "activate":
                        self._is_active = True
                        logger.info(f"[{self.device_id}] Received activation.")
                        self.on_activate(data.get("task_stack", []))
                    elif msg_type == "deactivate":
                        self._is_active = False
                        logger.info(f"[{self.device_id}] Received deactivation.")
                        self.on_deactivate()
                        
        except Exception as exc:
            logger.error(f"[{self.device_id}] Connection error: {exc}")

    def request_handoff(self, target_id: str, task_stack: list[str]):
        """Request the coordinator to shift control to another device."""
        if self.ws:
            payload = {
                "type": "handoff",
                "target_id": target_id,
                "task_stack": task_stack,
                "secret": self.shared_secret,
            }
            asyncio.run_coroutine_threadsafe(
                self.ws.send(json.dumps(payload)),
                self._loop
            )
