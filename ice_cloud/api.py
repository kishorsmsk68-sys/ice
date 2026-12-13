"""Authenticated FastAPI control plane for ICE Cloud 2.0 (Milestone 1)."""

from __future__ import annotations

import hmac
import json
import os
from typing import Any, Dict, Optional
from uuid import uuid4

from fastapi import Depends, FastAPI, Header, HTTPException, status
from pydantic import BaseModel, Field

from ice_cloud.jobs import JobRequest, JobStore
from ice_cloud.policy import PolicyDecision, PolicyEngine, PolicyInput
from ice_cloud.registry import BrainRegistry
from ice_cloud.router import BrainRouter


class RouteRequest(BaseModel):
    text: str = Field(..., min_length=1, max_length=4000)
    auto_submit: bool = False
    input: Dict[str, Any] = Field(default_factory=dict)
    idempotency_key: Optional[str] = Field(default=None, min_length=16, max_length=128)


def create_app(
    store: Optional[JobStore] = None,
    registry: Optional[BrainRegistry] = None,
    api_token: Optional[str] = None,
) -> FastAPI:
    """Build the authenticated ICE Cloud control-plane FastAPI application."""
    job_store = store or JobStore()
    brain_registry = registry or BrainRegistry()
    policy_engine = PolicyEngine(brain_registry)
    brain_router = BrainRouter(brain_registry)

    app = FastAPI(title="ICE Cloud 2.0 Control Plane", version="0.1.0")
    app.state.store = job_store
    app.state.registry = brain_registry
    app.state.policy = policy_engine
    app.state.router = brain_router

    def _require_auth(
        authorization: Optional[str] = Header(default=None),
        x_tenant_id: Optional[str] = Header(default="personal_ice"),
    ) -> Dict[str, str]:
        expected = api_token if api_token is not None else os.environ.get("ICE_CLOUD_API_TOKEN", "")
        if not expected:
            raise HTTPException(
                status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
                detail="Control plane token not configured",
            )
        if not authorization or not authorization.startswith("Bearer "):
            raise HTTPException(
                status_code=status.HTTP_401_UNAUTHORIZED,
                detail="Missing or invalid Authorization header",
            )
        provided = authorization.removeprefix("Bearer ").strip()
        if not hmac.compare_digest(provided, expected):
            raise HTTPException(
                status_code=status.HTTP_401_UNAUTHORIZED,
                detail="Invalid bearer token",
            )
        tenant = (x_tenant_id or "personal_ice").strip() or "personal_ice"
        return {"subject": "owner", "tenant": tenant}

    @app.get("/health")
    def health() -> Dict[str, Any]:
        return {
            "status": "ok",
            "brains_enabled": len(brain_registry.list_enabled()),
        }

    @app.get("/brains")
    def list_brains(caller: Dict[str, str] = Depends(_require_auth)) -> Dict[str, Any]:
        return {
            "brains": [
                {
                    "brain_id": b.brain_id,
                    "version": b.version,
                    "status": b.status,
                    "capabilities": b.capabilities,
                }
                for b in brain_registry.list_all()
            ]
        }

    @app.post("/jobs", status_code=status.HTTP_201_CREATED)
    def submit_job(
        req: JobRequest,
        caller: Dict[str, str] = Depends(_require_auth),
    ) -> Dict[str, Any]:
        manifest = brain_registry.get(req.brain_id)
        if manifest is None or manifest.status != "enabled":
            job_store.record_audit(
                job_id=None,
                actor=caller["subject"],
                brain_id=req.brain_id,
                tool=req.intent,
                resource="job_submit",
                decision="DENY",
                outcome="rejected_unknown_or_disabled_brain",
            )
            raise HTTPException(status_code=status.HTTP_403_FORBIDDEN, detail="Brain unavailable or denied")

        policy_res = policy_engine.evaluate(
            PolicyInput(
                subject=caller["subject"],
                tenant=caller["tenant"],
                brain=req.brain_id,
                tool=req.intent,
                resource="job_submit",
                data_class="public_status",
                risk=req.risk,
                approval="none",
            )
        )
        if policy_res.decision != PolicyDecision.ALLOW:
            if policy_res.decision == PolicyDecision.REQUIRE_HUMAN_APPROVAL and req.allow_pending_approval:
                pass
            else:
                job_store.record_audit(
                    job_id=None,
                    actor=caller["subject"],
                    brain_id=req.brain_id,
                    tool=req.intent,
                    resource="job_submit",
                    decision=policy_res.decision.value,
                    outcome="denied_at_submit",
                    details={"reason": policy_res.reason},
                )
                code = (
                    status.HTTP_403_FORBIDDEN
                    if policy_res.decision == PolicyDecision.DENY
                    else status.HTTP_409_CONFLICT
                )
                raise HTTPException(status_code=code, detail=policy_res.reason)

        row, created = job_store.create_or_get_job(
            req,
            requester_id=caller["subject"],
            tenant_id=caller["tenant"],
            brain_version=manifest.version,
        )
        job_store.record_audit(
            job_id=row["job_id"],
            actor=caller["subject"],
            brain_id=req.brain_id,
            tool=req.intent,
            resource="job_submit",
            decision="ALLOW",
            outcome="created" if created else "idempotent_replay",
        )
        return {
            "job_id": row["job_id"],
            "status": row["status"],
            "brain_id": row["brain_id"],
            "brain_version": row["brain_version"],
            "created": created,
        }

    @app.get("/jobs/{job_id}")
    def get_job(
        job_id: str,
        caller: Dict[str, str] = Depends(_require_auth),
    ) -> Dict[str, Any]:
        row = job_store.get_job(job_id, tenant_id=caller["tenant"])
        if row is None:
            raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail="Job not found")
        return {
            "job_id": row["job_id"],
            "status": row["status"],
            "brain_id": row["brain_id"],
            "intent": row["intent"],
            "attempt_count": row["attempt_count"],
            "output": json.loads(row["output_json"]) if row["output_json"] else None,
            "error": row["error_text"],
        }

    @app.post("/jobs/{job_id}/approve")
    def approve_job(
        job_id: str,
        caller: Dict[str, str] = Depends(_require_auth),
    ) -> Dict[str, Any]:
        row = job_store.approve_job(job_id, tenant_id=caller["tenant"])
        if row is None:
            raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail="Job not found")
        job_store.record_audit(
            job_id=job_id,
            actor=caller["subject"],
            brain_id=row["brain_id"],
            tool=row["intent"],
            resource="job_approve",
            decision="ALLOW",
            outcome="approved_by_owner",
        )
        return {
            "job_id": row["job_id"],
            "status": row["status"],
            "approval_state": row["approval_state"],
        }

    @app.get("/jobs/{job_id}/audit")
    def get_job_audit(
        job_id: str,
        caller: Dict[str, str] = Depends(_require_auth),
    ) -> Dict[str, Any]:
        row = job_store.get_job(job_id, tenant_id=caller["tenant"])
        if row is None:
            raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail="Job not found")
        return {"job_id": job_id, "events": job_store.list_audit_for_job(job_id)}

    @app.post("/route")
    def route_request(
        req: RouteRequest,
        caller: Dict[str, str] = Depends(_require_auth),
    ) -> Dict[str, Any]:
        decision = brain_router.route(req.text)
        job_info: Optional[Dict[str, Any]] = None
        if req.auto_submit and not decision.needs_clarification:
            job_req = JobRequest(
                brain_id=decision.brain_id,
                intent=decision.intent,
                input=req.input or {"text": req.text},
                idempotency_key=req.idempotency_key or f"route:{uuid4().hex}",
                risk=decision.risk,
                allow_pending_approval=decision.risk in ("high", "critical"),
            )
            job_info = submit_job(job_req, caller=caller)
        return {
            "decision": decision.model_dump(),
            "job": job_info,
        }

    return app
