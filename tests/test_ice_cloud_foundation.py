"""Milestone 1 (ICE Cloud Foundation) & Appendix C security/durability tests."""

from __future__ import annotations

import time
from fastapi.testclient import TestClient

from ice_cloud.api import create_app
from ice_cloud.jobs import JobStatus, JobStore, redact_dict
from ice_cloud.policy import PolicyDecision, PolicyEngine, PolicyInput
from ice_cloud.registry import BrainRegistry
from ice_cloud.worker import CloudWorker


def _make_stack(tmp_path):
    store = JobStore(db_path=tmp_path / "cloud_test.db")
    registry = BrainRegistry()
    app = create_app(store=store, registry=registry, api_token="test-secret-token-123")
    client = TestClient(app)
    return store, registry, client


def test_anonymous_and_invalid_token_rejected(tmp_path):
    """Appendix C: Anonymous or invalid-token requests must fail closed (401)."""
    _, _, client = _make_stack(tmp_path)

    r1 = client.get("/jobs/job_123")
    assert r1.status_code == 401
    assert "job_123" not in r1.text

    r2 = client.post(
        "/jobs",
        headers={"Authorization": "Bearer wrong-token"},
        json={
            "brain_id": "system",
            "intent": "system.ping",
            "input": {},
            "idempotency_key": "idem_key_1234567890",
        },
    )
    assert r2.status_code == 401


def test_cross_brain_isolation_and_default_deny(tmp_path):
    """Appendix C: Blender brain cannot invoke WhatsApp tools or read WhatsApp data."""
    registry = BrainRegistry()
    policy = PolicyEngine(registry)

    res_cross_tool = policy.evaluate(
        PolicyInput(
            subject="owner",
            tenant="personal_ice",
            brain="blender",
            tool="whatsapp.message.send",
            data_class="blender_assets",
            risk="low",
        )
    )
    assert res_cross_tool.decision == PolicyDecision.DENY

    res_cross_data = policy.evaluate(
        PolicyInput(
            subject="owner",
            tenant="personal_ice",
            brain="blender",
            tool="blender.scene.inspect",
            data_class="whatsapp_data",
            risk="low",
        )
    )
    assert res_cross_data.decision == PolicyDecision.DENY

    res_unknown_tool = policy.evaluate(
        PolicyInput(
            subject="owner",
            tenant="personal_ice",
            brain="system",
            tool="system.drop_database",
            data_class="public_status",
            risk="low",
        )
    )
    assert res_unknown_tool.decision == PolicyDecision.DENY

    res_high_risk = policy.evaluate(
        PolicyInput(
            subject="owner",
            tenant="personal_ice",
            brain="whatsapp",
            tool="whatsapp.message.send",
            data_class="whatsapp_data",
            risk="high",
            approval="none",
        )
    )
    assert res_high_risk.decision == PolicyDecision.REQUIRE_HUMAN_APPROVAL


def test_idempotency_and_tenant_isolation(tmp_path):
    """Submitting the same idempotency_key twice never creates duplicate jobs."""
    store, registry, client = _make_stack(tmp_path)
    headers = {"Authorization": "Bearer test-secret-token-123", "X-Tenant-Id": "tenant_a"}

    payload = {
        "brain_id": "system",
        "intent": "system.echo",
        "input": {"msg": "hello cloud"},
        "idempotency_key": "unique_idem_key_0001",
    }
    r1 = client.post("/jobs", headers=headers, json=payload)
    r2 = client.post("/jobs", headers=headers, json=payload)
    assert r1.status_code == 201 and r2.status_code == 201
    assert r1.json()["created"] is True
    assert r2.json()["created"] is False
    assert r1.json()["job_id"] == r2.json()["job_id"]

    job_id = r1.json()["job_id"]

    # Cross-tenant lookup must not disclose job
    other_headers = {"Authorization": "Bearer test-secret-token-123", "X-Tenant-Id": "tenant_b"}
    assert client.get(f"/jobs/{job_id}", headers=other_headers).status_code == 404

    worker = CloudWorker(store=store, registry=registry)
    assert worker.process_once() == job_id

    r_status = client.get(f"/jobs/{job_id}", headers=headers)
    assert r_status.status_code == 200
    body = r_status.json()
    assert body["status"] == JobStatus.VERIFIED.value
    assert body["output"] == {"echo": {"msg": "hello cloud"}}


def test_worker_crash_and_restart_recovery(tmp_path):
    """26.1 DoD: Simulate worker crash mid-job; new worker reclaims expired lease and finishes once."""
    store, registry, client = _make_stack(tmp_path)
    headers = {"Authorization": "Bearer test-secret-token-123"}

    r = client.post(
        "/jobs",
        headers=headers,
        json={
            "brain_id": "system",
            "intent": "system.ping",
            "input": {"check": 1},
            "idempotency_key": "crash_recovery_idem_01",
        },
    )
    job_id = r.json()["job_id"]

    # Worker 1 claims job with a tiny 0.05s lease, then crashes without completing
    claimed = store.claim_next_job(worker_id="crashed_worker", lease_seconds=0.05)
    assert claimed is not None and claimed["job_id"] == job_id
    assert claimed["status"] == JobStatus.CLAIMED.value

    time.sleep(0.08)

    # Worker 2 starts after restart, reclaims expired lease, and completes cleanly
    worker2 = CloudWorker(store=store, registry=registry, worker_id="recovered_worker")
    assert worker2.process_once() == job_id

    job = client.get(f"/jobs/{job_id}", headers=headers).json()
    assert job["status"] == JobStatus.VERIFIED.value
    assert job["attempt_count"] == 2
    assert job["output"]["pong"] is True


def test_secret_redaction_in_audit_and_output():
    cleaned = redact_dict({"api_token": "super-secret", "nested": {"password": "123", "safe": "ok"}})
    assert cleaned["api_token"] == "[REDACTED]"
    assert cleaned["nested"]["password"] == "[REDACTED]"
    assert cleaned["nested"]["safe"] == "ok"
