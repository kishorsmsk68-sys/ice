"""Tests for Task 4: Coordinator shared-secret auth and websockets 16.x handler signature."""

from __future__ import annotations

import asyncio
import json

import websockets

from ice.network import NetworkCoordinator


def test_coordinator_rejects_missing_or_wrong_secret_and_supports_websockets_16():
    async def _run():
        coord = NetworkCoordinator(port=0, shared_secret="top-secret-test")
        async with websockets.serve(coord._handle_client, "127.0.0.1", 0) as server:
            port = server.sockets[0].getsockname()[1]
            uri = f"ws://127.0.0.1:{port}"

            # 1. Register without secret -> rejected (unauthorized)
            async with websockets.connect(uri) as ws:
                await ws.send(json.dumps({"type": "register", "device_id": "rogue"}))
                reply = json.loads(await asyncio.wait_for(ws.recv(), timeout=2))
                assert reply == {"type": "error", "error": "unauthorized"}
                assert "rogue" not in coord.registry

            # 2. Handoff before register (even with secret) -> rejected
            async with websockets.connect(uri) as ws:
                await ws.send(json.dumps({
                    "type": "handoff",
                    "target_id": "dev-b",
                    "task_stack": ["t1"],
                    "secret": "top-secret-test",
                }))
                reply = json.loads(await asyncio.wait_for(ws.recv(), timeout=2))
                assert reply == {"type": "error", "error": "unauthorized"}

            # 3. Register two valid nodes & handoff with wrong vs valid secret
            async with websockets.connect(uri) as ws_a, websockets.connect(uri) as ws_b:
                await ws_a.send(json.dumps({
                    "type": "register",
                    "device_id": "dev-a",
                    "secret": "top-secret-test",
                }))
                act_a = json.loads(await asyncio.wait_for(ws_a.recv(), timeout=2))
                assert act_a == {"type": "activate"}

                await ws_b.send(json.dumps({
                    "type": "register",
                    "device_id": "dev-b",
                    "secret": "top-secret-test",
                }))
                await asyncio.sleep(0.05)
                assert "dev-a" in coord.registry and "dev-b" in coord.registry

                # Valid handoff dev-a -> dev-b
                await ws_a.send(json.dumps({
                    "type": "handoff",
                    "target_id": "dev-b",
                    "task_stack": ["open notes"],
                    "secret": "top-secret-test",
                }))
                deact_a = json.loads(await asyncio.wait_for(ws_a.recv(), timeout=2))
                act_b = json.loads(await asyncio.wait_for(ws_b.recv(), timeout=2))
                assert deact_a == {"type": "deactivate"}
                assert act_b == {"type": "activate", "task_stack": ["open notes"]}

                # Handoff with wrong secret -> rejected
                await ws_b.send(json.dumps({
                    "type": "handoff",
                    "target_id": "dev-a",
                    "task_stack": ["evil"],
                    "secret": "wrong",
                }))
                err = json.loads(await asyncio.wait_for(ws_b.recv(), timeout=2))
                assert err == {"type": "error", "error": "unauthorized"}

    asyncio.run(_run())


def test_coordinator_fails_closed_when_no_secret_configured(monkeypatch):
    monkeypatch.delenv("ICE_COORDINATOR_SECRET", raising=False)

    async def _run():
        coord = NetworkCoordinator(port=0)
        async with websockets.serve(coord._handle_client, "127.0.0.1", 0) as server:
            port = server.sockets[0].getsockname()[1]
            async with websockets.connect(f"ws://127.0.0.1:{port}") as ws:
                await ws.send(json.dumps({"type": "register", "device_id": "dev-x", "secret": ""}))
                reply = json.loads(await asyncio.wait_for(ws.recv(), timeout=2))
                assert reply == {"type": "error", "error": "unauthorized"}
                assert coord.registry == {}

    asyncio.run(_run())
