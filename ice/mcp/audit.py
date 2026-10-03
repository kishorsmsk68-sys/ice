"""Append-only local audit trail for MCP calls."""

from __future__ import annotations

import json
import time
from pathlib import Path
from typing import Any

from ice.config import cfg


_SENSITIVE_KEYS = {
    "access_token", "api_key", "authorization", "client_secret", "password",
    "refresh_token", "secret", "token", "credentials", "body", "content",
}


def _safe_value(value: Any, key: str = "") -> Any:
    """Keep audit records useful without persisting credentials or full content."""
    if key.lower() in _SENSITIVE_KEYS or any(part in key.lower() for part in ("token", "secret", "password")):
        return "[REDACTED]"
    if isinstance(value, dict):
        return {str(k): _safe_value(v, str(k)) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [_safe_value(item, key) for item in value[:50]]
    if isinstance(value, str):
        limit = max(64, cfg.production.audit_max_value_chars)
        return value if len(value) <= limit else value[:limit] + "…"
    return value


class MCPAuditLog:
    def __init__(self, path: str | Path = "logs/mcp_audit.jsonl") -> None:
        self.path = Path(path)

    def record(self, event: str, **data: Any) -> None:
        self.path.parent.mkdir(parents=True, exist_ok=True)
        entry = {
            "timestamp": time.time(),
            "event": event,
            **{str(key): _safe_value(value, str(key)) for key, value in data.items()},
        }
        with self.path.open("a", encoding="utf-8") as handle:
            handle.write(json.dumps(entry, ensure_ascii=True, default=str) + "\n")
