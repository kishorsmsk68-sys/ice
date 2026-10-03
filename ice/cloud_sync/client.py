"""Small standard-library client for the Ice sync Worker."""

from __future__ import annotations

import json
import os
from typing import Any
from urllib.error import HTTPError, URLError
from urllib.request import Request, urlopen


class CloudSyncError(RuntimeError):
    """Raised when the sync Worker cannot accept a request."""


class CloudSyncClient:
    def __init__(self, base_url: str | None = None, token: str | None = None, timeout: float = 10.0):
        self.base_url = (base_url or os.getenv("ICE_SYNC_URL", "")).rstrip("/")
        self.token = token or os.getenv("ICE_SYNC_TOKEN", "")
        self.timeout = timeout

    @property
    def enabled(self) -> bool:
        return os.getenv("ICE_SYNC_ENABLED", "false").lower() in {"1", "true", "yes"}

    def _request(self, method: str, path: str, payload: dict[str, Any] | None = None) -> dict[str, Any]:
        if not self.base_url or not self.token:
            raise CloudSyncError("ICE_SYNC_URL and ICE_SYNC_TOKEN are required")
        body = None if payload is None else json.dumps(payload).encode("utf-8")
        request = Request(
            f"{self.base_url}{path}",
            data=body,
            method=method,
            headers={
                "Authorization": f"Bearer {self.token}",
                "Accept": "application/json",
                "Content-Type": "application/json",
            },
        )
        try:
            with urlopen(request, timeout=self.timeout) as response:
                result = json.loads(response.read().decode("utf-8"))
        except (HTTPError, URLError, TimeoutError, json.JSONDecodeError) as exc:
            raise CloudSyncError(f"Sync request failed: {path}: {exc}") from exc
        if not isinstance(result, dict) or result.get("error"):
            raise CloudSyncError(f"Sync request rejected: {path}: {result}")
        return result

    def imagekit_auth(self) -> dict[str, Any]:
        return self._request("GET", "/api/imagekit/auth")

    def record_task(self, task_id: str, command: str, **fields: Any) -> dict[str, Any]:
        return self._request(
            "POST",
            "/api/tasks",
            {"task_id": task_id, "command": command, **fields},
        )

    def record_event(self, task_id: str, event_type: str, payload: dict[str, Any], **fields: Any) -> dict[str, Any]:
        return self._request(
            "POST",
            "/api/events",
            {"task_id": task_id, "event_type": event_type, "payload": payload, **fields},
        )

    def record_artifact(self, task_id: str, file_id: str, url: str, **fields: Any) -> dict[str, Any]:
        return self._request(
            "POST",
            "/api/artifacts",
            {"task_id": task_id, "file_id": file_id, "url": url, **fields},
        )
