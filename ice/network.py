"""
ice/network.py
──────────────
Multi-Device Orchestration (Phase 4).
Handles mDNS LAN discovery and WebSocket-based task relaying.

The network operates on a Deskflow-like client-server topology:
1. One device acts as the Coordinator (WebSocket Server + mDNS Broadcaster).
2. Other devices act as Nodes (WebSocket Clients + mDNS Listeners).
3. The Coordinator maintains a Device Registry and routes task handoffs.

SECURITY NOTE:
  - Multi-device mode is OFF by default (`ICE_MULTIDEVICE_ENABLED=1` to enable).
  - Set `ICE_COORDINATOR_HOST` to the bind/advertised IP (default `127.0.0.1`,
    e.g. this PC's Tailscale IP). Wildcard `0.0.0.0` is rejected.
  - Nodes may set `ICE_COORDINATOR_ADDRESS` (e.g. `100.64.0.5:8765` or
    `ws://100.64.0.5:8765`) or pass `coordinator_address` directly to skip mDNS
    (recommended over Tailscale).
  - Transport is plain unencrypted `ws://` WebSocket (do NOT roll custom crypto).
  - Use multi-device handoff ONLY over an encrypted private network such as
    Tailscale or WireGuard; never expose port 8765 on open Wi-Fi or the internet.
  - Both coordinator and nodes must set the same `ICE_COORDINATOR_SECRET`.
"""

from __future__ import annotations

import asyncio
import hmac
import json
import os
import socket
import threading
from typing import Any, Callable
from urllib.parse import urlsplit

import websockets
from loguru import logger
from zeroconf import ServiceBrowser, ServiceInfo, Zeroconf

_MDNS_TYPE = "_iceai._tcp.local."
_DEFAULT_COORDINATOR_HOST = "127.0.0.1"
_DEFAULT_COORDINATOR_PORT = 8765


def resolve_coordinator_host(host: str | None = None) -> str:
    """Resolve ICE_COORDINATOR_HOST (default 127.0.0.1) and reject wildcard binds."""
    raw = os.environ.get("ICE_COORDINATOR_HOST", "") if host is None else host
    resolved = str(raw).strip() or _DEFAULT_COORDINATOR_HOST
    if resolved in ("0.0.0.0", "::"):
        raise ValueError(
            f"Invalid ICE_COORDINATOR_HOST '{resolved}': wildcard binds are rejected. "
            "Set it to 127.0.0.1 or this PC's Tailscale IP."
        )
    return resolved


def parse_coordinator_address(
    address: str | None = None,
    default_port: int = _DEFAULT_COORDINATOR_PORT,
) -> tuple[str, int] | None:
    """Parse a direct coordinator address (host, host:port, or ws://host:port).

    Reads ICE_COORDINATOR_ADDRESS when address is None. Returns None if unset/empty.
    """
    raw = os.environ.get("ICE_COORDINATOR_ADDRESS", "") if address is None else address
    value = str(raw).strip()
    if not value:
        return None
    candidate = value if "://" in value else f"ws://{value}"
    parsed = urlsplit(candidate)
    if parsed.scheme != "ws":
        raise ValueError(
            f"Unsupported coordinator scheme '{parsed.scheme}': only plain ws:// is supported "
            "(run over Tailscale or WireGuard)."
        )
    host = parsed.hostname or ""
    if not host or host in ("0.0.0.0", "::"):
        raise ValueError(
            f"Invalid coordinator address '{value}': provide 127.0.0.1, a Tailscale IP, or hostname."
        )
    port = parsed.port if parsed.port is not None else default_port
    if not (1 <= port <= 65535):
        raise ValueError(f"Invalid coordinator port {port} in '{value}'.")
    return (host, port)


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


def broadcast_coordinator(port: int, host: str | None = None) -> Zeroconf:
    """Announce this device as the Coordinator using ICE_COORDINATOR_HOST."""
    ip = resolve_coordinator_host(host)
    try:
        packed_addr = socket.inet_aton(ip)
    except OSError:
        resolved_ip = socket.gethostbyname(ip)
        packed_addr = socket.inet_aton(resolved_ip)
        ip = resolved_ip
    info = ServiceInfo(
        _MDNS_TYPE,
        "IceCoordinator._iceai._tcp.local.",
        addresses=[packed_addr],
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

    def __init__(
        self,
        port: int = _DEFAULT_COORDINATOR_PORT,
        shared_secret: str | None = None,
        host: str | None = None,
    ):
        self.host = resolve_coordinator_host(host)
        self.port = port
        self.bound_port: int | None = None
        self.shared_secret = (
            shared_secret
            if shared_secret is not None
            else os.environ.get("ICE_COORDINATOR_SECRET", "")
        )
        self.registry: dict[str, Any] = {}
        self.active_device_id: str | None = None
        self._loop = asyncio.new_event_loop()
        self._thread = threading.Thread(target=self._run_loop, daemon=True)
        self._ready = threading.Event()
        self._stop_event: asyncio.Event | None = None
        self._zc: Zeroconf | None = None

    def _is_authorized(self, provided: Any) -> bool:
        if not self.shared_secret or not isinstance(provided, str) or not provided:
            return False
        return hmac.compare_digest(provided, self.shared_secret)

    def start(self, *, advertise_mdns: bool = True):
        if advertise_mdns:
            self._zc = broadcast_coordinator(self.port, host=self.host)
        self._thread.start()
        self._ready.wait(timeout=3.0)

    def stop(self):
        if self._stop_event is not None and not self._loop.is_closed():
            try:
                self._loop.call_soon_threadsafe(self._stop_event.set)
            except RuntimeError:
                pass
        if self._thread.is_alive():
            self._thread.join(timeout=3.0)
        if self._zc is not None:
            try:
                self._zc.close()
            except Exception:
                pass
            self._zc = None

    def _run_loop(self):
        asyncio.set_event_loop(self._loop)
        try:
            self._loop.run_until_complete(self._serve_async())
        finally:
            self._ready.set()
            try:
                self._loop.close()
            except Exception:
                pass

    async def _serve_async(self):
        self._stop_event = asyncio.Event()
        async with websockets.serve(self._handle_client, self.host, self.port) as server:
            if server.sockets:
                self.bound_port = server.sockets[0].getsockname()[1]
            self._ready.set()
            await self._stop_event.wait()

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
                    await websocket.send(json.dumps({
                        "type": "registered",
                        "ok": True,
                        "device_id": device_id,
                    }))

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
                        if self.active_device_id and self.active_device_id != target:
                            await self._send(self.active_device_id, {"type": "deactivate"})
                        self.active_device_id = target
                        await self._send(target, {
                            "type": "activate",
                            "task_stack": data.get("task_stack", [])
                        })
                        await websocket.send(json.dumps({
                            "type": "handoff_ack",
                            "ok": True,
                            "target_id": target,
                        }))
                    else:
                        logger.warning(f"[Coordinator] Handoff failed: target {target} not found")
                        await websocket.send(json.dumps({
                            "type": "handoff_ack",
                            "ok": False,
                            "error": "target_not_found",
                            "target_id": target,
                        }))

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
        coordinator_address: str | None = None,
    ):
        self.device_id = device_id
        self.on_activate = on_activate
        self.on_deactivate = on_deactivate
        self.shared_secret = (
            shared_secret
            if shared_secret is not None
            else os.environ.get("ICE_COORDINATOR_SECRET", "")
        )
        self.coordinator_address = parse_coordinator_address(coordinator_address)
        self.ws = None
        self._loop = asyncio.new_event_loop()
        self._thread = threading.Thread(target=self._run_loop, daemon=True)
        self._is_active = False
        self._registered = threading.Event()
        self._auth_failed = threading.Event()
        self.last_error: str | None = None
        self._ack_event = threading.Event()
        self._last_ack: dict[str, Any] | None = None

    def start(self, ip: str | None = None, port: int | None = None):
        if ip is None:
            if self.coordinator_address is None:
                raise ValueError(
                    "Coordinator address is required (pass ip/port, coordinator_address, "
                    "or set ICE_COORDINATOR_ADDRESS)."
                )
            target_ip, target_port = self.coordinator_address
        elif port is None:
            parsed = parse_coordinator_address(ip)
            if parsed is None:
                raise ValueError("Coordinator address cannot be empty.")
            target_ip, target_port = parsed
        else:
            target_ip = resolve_coordinator_host(ip)
            target_port = int(port)
        self.coordinator_address = (target_ip, target_port)
        self._thread.start()
        asyncio.run_coroutine_threadsafe(self._connect(target_ip, target_port), self._loop)

    def wait_until_ready(self, timeout: float = 3.0) -> bool:
        deadline = threading.Event()
        import time as _time
        end = _time.monotonic() + timeout
        while _time.monotonic() < end:
            if self._registered.is_set():
                return True
            if self._auth_failed.is_set():
                return False
            deadline.wait(0.02)
        return self._registered.is_set()

    def stop(self):
        if self.ws is not None and not self._loop.is_closed():
            try:
                fut = asyncio.run_coroutine_threadsafe(self.ws.close(), self._loop)
                fut.result(timeout=2.0)
            except Exception:
                pass
        if not self._loop.is_closed():
            try:
                self._loop.call_soon_threadsafe(self._loop.stop)
            except RuntimeError:
                pass
        if self._thread.is_alive():
            self._thread.join(timeout=2.0)

    def _run_loop(self):
        asyncio.set_event_loop(self._loop)
        try:
            self._loop.run_forever()
        finally:
            try:
                self._loop.close()
            except Exception:
                pass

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

                # Listen for commands and acknowledgments
                async for message in websocket:
                    data = json.loads(message)
                    msg_type = data.get("type")

                    if msg_type == "registered" and data.get("ok"):
                        self._registered.set()
                    elif msg_type == "error":
                        self.last_error = str(data.get("error", "error"))
                        if not self._registered.is_set():
                            self._auth_failed.set()
                        self._last_ack = {"ok": False, "error": self.last_error}
                        self._ack_event.set()
                    elif msg_type == "handoff_ack":
                        self._last_ack = data
                        self._ack_event.set()
                    elif msg_type == "activate":
                        self._is_active = True
                        logger.info(f"[{self.device_id}] Received activation.")
                        self.on_activate(data.get("task_stack", []))
                    elif msg_type == "deactivate":
                        self._is_active = False
                        logger.info(f"[{self.device_id}] Received deactivation.")
                        self.on_deactivate()

        except Exception as exc:
            if not (self._auth_failed.is_set() and self.last_error):
                self.last_error = str(exc)
            logger.error(f"[{self.device_id}] Connection error: {exc}")
        finally:
            self.ws = None
            if not self._registered.is_set():
                self._auth_failed.set()
            if not self._ack_event.is_set():
                self._last_ack = {"ok": False, "error": self.last_error or "disconnected"}
                self._ack_event.set()

    def request_handoff(self, target_id: str, task_stack: list[str], timeout: float = 3.0) -> bool:
        """Request the coordinator to shift control and wait for delivery confirmation."""
        if self.ws is None or not self.shared_secret or self._loop.is_closed():
            self.last_error = "disconnected" if self.ws is None else "missing_secret"
            return False
        self._last_ack = None
        self._ack_event.clear()
        payload = {
            "type": "handoff",
            "target_id": target_id,
            "task_stack": task_stack,
            "secret": self.shared_secret,
        }
        try:
            fut = asyncio.run_coroutine_threadsafe(
                self.ws.send(json.dumps(payload)),
                self._loop,
            )
            fut.result(timeout=timeout)
        except Exception as exc:
            self.last_error = str(exc)
            return False

        if not self._ack_event.wait(timeout=timeout):
            self.last_error = "ack_timeout"
            return False
        ack = self._last_ack or {}
        if ack.get("ok"):
            return True
        self.last_error = str(ack.get("error", "handoff_failed"))
        return False
