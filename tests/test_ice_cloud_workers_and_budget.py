"""Milestone 3 (Budget Policy, WhatsApp & Blender Cloud Worker Adapters) tests."""

from __future__ import annotations

from types import SimpleNamespace
from unittest.mock import patch

from fastapi.testclient import TestClient

from ice_cloud.api import create_app
from ice_cloud.budget import BudgetPolicy
from ice_cloud.jobs import JobStatus, JobStore
from ice_cloud.registry import BrainRegistry
from ice_cloud.worker import CloudWorker


def test_budget_policy_limits():
    bp = BudgetPolicy()
    assert bp.monthly_cloud_spend_limit_usd == 0.0
    assert bp.max_active_for_brain("whatsapp") == 1
    assert bp.max_active_for_brain("blender") == 1
    assert bp.max_active_for_brain("research") == 2


def test_whatsapp_draft_vs_send_approval_gate(tmp_path):
    store = JobStore(db_path=tmp_path / "wa_cloud.db")
    registry = BrainRegistry()
    app = create_app(store=store, registry=registry, api_token="tok-123")
    client = TestClient(app)
    headers = {"Authorization": "Bearer tok-123"}

    # 1. Draft is safe/reversible (allowed without high-risk approval)
    r_draft = client.post(
        "/jobs",
        headers=headers,
        json={
            "brain_id": "whatsapp",
            "intent": "whatsapp.message.draft",
            "input": {"target": "John", "message": "Hello from ICE Cloud"},
            "risk": "low",
            "idempotency_key": "wa_draft_idem_00001",
        },
    )
    assert r_draft.status_code == 201
    draft_id = r_draft.json()["job_id"]

    worker = CloudWorker(store=store, registry=registry)
    assert worker.process_once() == draft_id
    done_draft = client.get(f"/jobs/{draft_id}", headers=headers).json()
    assert done_draft["status"] == JobStatus.VERIFIED.value
    assert done_draft["output"]["sent"] is False

    # 2. High-risk external send without approval is blocked at submit (409)
    r_send_unapproved = client.post(
        "/jobs",
        headers=headers,
        json={
            "brain_id": "whatsapp",
            "intent": "whatsapp.message.send",
            "input": {"target": "John", "message": "Hi"},
            "risk": "high",
            "idempotency_key": "wa_send_idem_000002",
        },
    )
    assert r_send_unapproved.status_code == 409


def test_whatsapp_approved_worker_execution_uses_kernel(tmp_path):
    store = JobStore(db_path=tmp_path / "wa_exec.db")
    registry = BrainRegistry()
    worker = CloudWorker(store=store, registry=registry)

    fake_res = SimpleNamespace(success=True, operation_id="op_123", error=None)
    with patch("ice.skills.whatsapp.kernel.get_whatsapp_kernel") as mock_get_k:
        mock_get_k.return_value.execute_sync.return_value = fake_res
        out = worker._handle_whatsapp_send(
            {"target": "John", "message": "Approved hello", "idempotency_key": "idem_99"}
        )
        assert out["sent"] is True
        assert out["operation_id"] == "op_123"
        mock_get_k.return_value.execute_sync.assert_called_once()


def test_blender_worker_validates_ast_and_rejects_unsafe_script(tmp_path):
    store = JobStore(db_path=tmp_path / "bl_cloud.db")
    registry = BrainRegistry()
    worker = CloudWorker(store=store, registry=registry)

    # Safe inspect
    res = worker._handle_blender_inspect({"prompt": "create a bouncing ball animation"})
    assert res["is_animation"] is True

    # Unsafe script rejected by AST validator
    import pytest
    with pytest.raises(ValueError, match="rejected by AST validator"):
        worker._handle_blender_execute({"script_code": "import os\nos.system('whoami')"})
