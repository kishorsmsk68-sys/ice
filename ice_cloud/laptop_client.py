"""Lightweight HTTPS client connecting the Windows laptop to ICE Cloud 2.0."""

from __future__ import annotations

import os
from typing import Any, Dict, Optional

import httpx


class LaptopBridgeClient:
    """Submits, approves, and polls durable jobs on ICE Cloud from the laptop."""

    def __init__(
        self,
        base_url: str,
        api_token: str,
        tenant_id: str = "personal_ice",
        timeout_s: float = 15.0,
        client: Optional[httpx.Client] = None,
    ) -> None:
        self.base_url = base_url.rstrip("/")
        self.headers = {
            "Authorization": f"Bearer {api_token}",
            "X-Tenant-Id": tenant_id,
        }
        self._client = client or httpx.Client(base_url=self.base_url, timeout=timeout_s)

    @classmethod
    def from_env(cls) -> Optional["LaptopBridgeClient"]:
        base_url = os.environ.get("ICE_CLOUD_URL", "").strip()
        api_token = os.environ.get("ICE_CLOUD_API_TOKEN", "").strip()
        if not base_url or not api_token:
            return None
        tenant_id = os.environ.get("ICE_CLOUD_TENANT_ID", "personal_ice").strip() or "personal_ice"
        return cls(base_url=base_url, api_token=api_token, tenant_id=tenant_id)

    def health(self) -> Dict[str, Any]:
        resp = self._client.get("/health")
        resp.raise_for_status()
        return resp.json()

    def route(
        self,
        text: str,
        *,
        auto_submit: bool = False,
        input_data: Optional[Dict[str, Any]] = None,
        idempotency_key: Optional[str] = None,
    ) -> Dict[str, Any]:
        payload: Dict[str, Any] = {
            "text": text,
            "auto_submit": auto_submit,
            "input": input_data or {},
        }
        if idempotency_key:
            payload["idempotency_key"] = idempotency_key
        resp = self._client.post("/route", headers=self.headers, json=payload)
        resp.raise_for_status()
        return resp.json()

    def submit_job(
        self,
        *,
        brain_id: str,
        intent: str,
        input_data: Dict[str, Any],
        idempotency_key: str,
        risk: str = "low",
        allow_pending_approval: bool = False,
    ) -> Dict[str, Any]:
        resp = self._client.post(
            "/jobs",
            headers=self.headers,
            json={
                "brain_id": brain_id,
                "intent": intent,
                "input": input_data,
                "idempotency_key": idempotency_key,
                "risk": risk,
                "allow_pending_approval": allow_pending_approval,
            },
        )
        resp.raise_for_status()
        return resp.json()

    def approve_job(self, job_id: str) -> Dict[str, Any]:
        resp = self._client.post(f"/jobs/{job_id}/approve", headers=self.headers)
        resp.raise_for_status()
        return resp.json()

    def get_job(self, job_id: str) -> Dict[str, Any]:
        resp = self._client.get(f"/jobs/{job_id}", headers=self.headers)
        resp.raise_for_status()
        return resp.json()
