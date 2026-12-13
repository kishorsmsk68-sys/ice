"""Milestone 4 (ModelGateway Privacy, BrainRouter & Approval Flow) tests."""

from __future__ import annotations

from types import SimpleNamespace
from unittest.mock import patch

import pytest
from fastapi.testclient import TestClient

from ice_cloud.api import create_app
from ice_cloud.gateway import ModelGateway, ModelRequest, PrivacyPolicyError
from ice_cloud.jobs import JobStatus, JobStore
from ice_cloud.registry import BrainRegistry
from ice_cloud.router import BrainRouter
from ice_cloud.worker import CloudWorker


def test_model_gateway_blocks_private_and_secret_data_on_free_tier():
    """Appendix C: Free-tier model request with private WhatsApp transcript must be blocked."""
    gw = ModelGateway()

    with pytest.raises(PrivacyPolicyError, match="Private data"):
        gw.call(
            ModelRequest(
                brain_id="whatsapp",
                prompt="Private chat: meet me at 5pm",
                data_class="private",
            ),
            provider="gemini_free",
            invoke_fn=lambda p, m: "ok",
        )

    with pytest.raises(PrivacyPolicyError, match="Secret data"):
        gw.call(
            ModelRequest(
                brain_id="system",
                prompt="API_KEY=12345",
                data_class="secret",
            ),
            provider="local_ollama",
            invoke_fn=lambda p, m: "ok",
        )

    # Public/synthetic prompt is allowed on free tier
    res = gw.call(
        ModelRequest(brain_id="blender", prompt="Cube mesh dims", data_class="public"),
        provider="gemini_free",
        invoke_fn=lambda p, m: f"ok:{m}",
    )
    assert res["output"] == "ok:1024"


def test_brain_router_deterministic_routing():
    router = BrainRouter(BrainRegistry())

    r_wa = router.route("send whatsapp message to John saying hello")
    assert r_wa.brain_id == "whatsapp"
    assert r_wa.intent == "whatsapp.message.send"
    assert r_wa.risk == "high"

    r_bl = router.route("create a 3d blender animation of a spaceship")
    assert r_bl.brain_id == "blender"
    assert r_bl.intent == "blender.project.execute"

    r_res = router.route("search official Blender documentation for constraints")
    assert r_res.brain_id == "research"
    assert r_res.intent == "research.doc.retrieve"

    r_ambig = router.route("do the thing")
    assert r_ambig.needs_clarification is True


def test_high_risk_whatsapp_submit_pending_then_approve_and_execute(tmp_path):
    store = JobStore(db_path=tmp_path / "approve_flow.db")
    registry = BrainRegistry()
    app = create_app(store=store, registry=registry, api_token="tok-123")
    client = TestClient(app)
    headers = {"Authorization": "Bearer tok-123"}

    # Submit high-risk WhatsApp send with allow_pending_approval=True
    r = client.post(
        "/jobs",
        headers=headers,
        json={
            "brain_id": "whatsapp",
            "intent": "whatsapp.message.send",
            "input": {"target": "John", "message": "Approved update", "idempotency_key": "wa_idem_key_0001"},
            "risk": "high",
            "allow_pending_approval": True,
            "idempotency_key": "wa_idem_key_0001",
        },
    )
    assert r.status_code == 201
    job_id = r.json()["job_id"]
    assert r.json()["status"] == JobStatus.WAITING.value

    # Worker must NOT pick up WAITING job before approval
    worker = CloudWorker(store=store, registry=registry)
    assert worker.process_once() is None

    # Owner approves via /jobs/{id}/approve
    r_app = client.post(f"/jobs/{job_id}/approve", headers=headers)
    assert r_app.status_code == 200
    assert r_app.json()["status"] == JobStatus.QUEUED.value

    # Worker now executes safely
    fake_res = SimpleNamespace(success=True, operation_id="op_approved_1", error=None)
    with patch("ice.skills.whatsapp.kernel.get_whatsapp_kernel") as mock_get_k:
        mock_get_k.return_value.execute_sync.return_value = fake_res
        assert worker.process_once() == job_id

    final_job = client.get(f"/jobs/{job_id}", headers=headers).json()
    assert final_job["status"] == JobStatus.VERIFIED.value
    assert final_job["output"]["sent"] is True
