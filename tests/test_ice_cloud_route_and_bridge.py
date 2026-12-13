"""Tests for Milestone 5: POST /route, LaptopBridgeClient.route, and CloudBridge."""

from __future__ import annotations

import httpx
from fastapi.testclient import TestClient

from ice.cloud_bridge import CloudBridge
from ice_cloud.api import create_app
from ice_cloud.jobs import JobStore
from ice_cloud.laptop_client import LaptopBridgeClient
from ice_cloud.registry import BrainRegistry


def test_post_route_decision_and_auto_submit(tmp_path):
    store = JobStore(db_path=tmp_path / "route.db")
    app = create_app(store=store, registry=BrainRegistry(), api_token="tok-route")
    client = TestClient(app)
    headers = {"Authorization": "Bearer tok-route"}

    # 1. Dry-run route (no job created)
    r1 = client.post("/route", headers=headers, json={"text": "search Blender documentation"})
    assert r1.status_code == 200
    d1 = r1.json()
    assert d1["decision"]["brain_id"] == "research"
    assert d1["decision"]["intent"] == "research.doc.retrieve"
    assert d1["job"] is None

    # 2. Auto-submit low-risk research job -> QUEUED
    r2 = client.post(
        "/route",
        headers=headers,
        json={
            "text": "search Blender documentation",
            "auto_submit": True,
            "idempotency_key": "route-res-1-000001",
        },
    )
    assert r2.status_code == 200
    d2 = r2.json()
    assert d2["job"]["brain_id"] == "research"
    assert d2["job"]["status"] == "QUEUED"

    # 3. Auto-submit high-risk WhatsApp send -> WAITING (human approval)
    r3 = client.post(
        "/route",
        headers=headers,
        json={
            "text": "send whatsapp message to John",
            "auto_submit": True,
            "idempotency_key": "route-wa-1-0000001",
        },
    )
    assert r3.status_code == 200
    d3 = r3.json()
    assert d3["decision"]["brain_id"] == "whatsapp"
    assert d3["decision"]["risk"] == "high"
    assert d3["job"]["status"] == "WAITING"


def test_cloud_bridge_disabled_and_fallback(monkeypatch, tmp_path):
    monkeypatch.delenv("ICE_CLOUD_URL", raising=False)
    monkeypatch.delenv("ICE_CLOUD_API_TOKEN", raising=False)

    disabled = CloudBridge()
    assert disabled.enabled is False
    assert disabled.maybe_offload("search docs") is None

    # Connected via TestClient
    store = JobStore(db_path=tmp_path / "bridge.db")
    app = create_app(store=store, registry=BrainRegistry(), api_token="tok-br")
    test_client = TestClient(app)
    bridge_client = LaptopBridgeClient(
        base_url="http://testserver",
        api_token="tok-br",
        client=test_client,
    )
    bridge = CloudBridge(client=bridge_client)
    assert bridge.enabled is True
    res = bridge.maybe_offload("create 3d blender animation", auto_submit=True, idempotency_key="bridge-key-0000001")
    assert res is not None
    assert res["decision"]["brain_id"] == "blender"
    assert res["job"]["status"] == "QUEUED"

    # Graceful fallback when cloud is unreachable
    broken_http = httpx.Client(base_url="http://127.0.0.1:1", timeout=0.2)
    broken_bridge = CloudBridge(
        client=LaptopBridgeClient(base_url="http://127.0.0.1:1", api_token="x", client=broken_http)
    )
    assert broken_bridge.maybe_offload("ping") is None


def test_agent_try_cloud_offload_respects_flag_and_allowed_brains(monkeypatch, tmp_path):
    from ice.agent import Agent

    store = JobStore(db_path=tmp_path / "agent_offload.db")
    app = create_app(store=store, registry=BrainRegistry(), api_token="tok-ag")
    test_client = TestClient(app)

    fake_agent = Agent.__new__(Agent)
    events = []

    class _FakeUI:
        def emit(self, kind, payload):
            events.append((kind, payload))

    fake_agent._ui = _FakeUI()
    fake_agent.cloud_bridge = CloudBridge(
        client=LaptopBridgeClient(base_url="http://testserver", api_token="tok-ag", client=test_client)
    )

    # Disabled by default
    monkeypatch.delenv("ICE_CLOUD_OFFLOAD_ENABLED", raising=False)
    assert fake_agent._try_cloud_offload("search Blender documentation") is False

    # Enabled: research offloads, local blender stays local by default
    monkeypatch.setenv("ICE_CLOUD_OFFLOAD_ENABLED", "1")
    monkeypatch.delenv("ICE_CLOUD_OFFLOAD_BRAINS", raising=False)

    assert fake_agent._try_cloud_offload("create a 3d blender spaceship") is False
    assert fake_agent._try_cloud_offload("search Blender documentation") is True
    assert any(k == "chat" and "research" in str(v) for k, v in events)


def test_job_store_env_db_path_and_embedded_worker(monkeypatch, tmp_path):
    import threading
    import time
    from ice_cloud.server import start_embedded_worker

    db_file = tmp_path / "env_ice_cloud.db"
    monkeypatch.setenv("ICE_CLOUD_DB_PATH", str(db_file))
    store = JobStore()
    assert store.db_path == db_file

    registry = BrainRegistry()
    app = create_app(store=store, registry=registry, api_token="tok-srv")
    client = TestClient(app)

    stop_event = threading.Event()
    t = start_embedded_worker(store, registry, stop_event)
    try:
        r = client.post(
            "/jobs",
            headers={"Authorization": "Bearer tok-srv"},
            json={
                "brain_id": "system",
                "intent": "system.ping",
                "input": {},
                "idempotency_key": "embedded-worker-0001",
                "risk": "low",
            },
        )
        assert r.status_code == 201
        job_id = r.json()["job_id"]

        deadline = time.time() + 3.0
        status_val = None
        while time.time() < deadline:
            status_val = client.get(f"/jobs/{job_id}", headers={"Authorization": "Bearer tok-srv"}).json()["status"]
            if status_val == "VERIFIED":
                break
            time.sleep(0.05)
        assert status_val == "VERIFIED"
    finally:
        stop_event.set()
        t.join(timeout=2.0)
