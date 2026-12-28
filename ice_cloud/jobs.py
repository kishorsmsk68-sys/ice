"""Durable job, outbox, lease, checkpoint, and redacted audit store."""

from __future__ import annotations

import json
import os
import re
import sqlite3
import threading
import time
import uuid
from enum import Enum
from pathlib import Path
from typing import Any, Dict, List, Literal, Optional

from pydantic import BaseModel, Field


class JobStatus(str, Enum):
    RECEIVED = "RECEIVED"
    VALIDATED = "VALIDATED"
    QUEUED = "QUEUED"
    CLAIMED = "CLAIMED"
    RUNNING = "RUNNING"
    WAITING = "WAITING"
    SUCCEEDED = "SUCCEEDED"
    VERIFIED = "VERIFIED"
    FAILED = "FAILED"
    DEAD_LETTER = "DEAD_LETTER"


class JobRequest(BaseModel):
    brain_id: str = Field(min_length=2, max_length=64)
    intent: str = Field(min_length=3, max_length=128)
    input: Dict[str, Any] = Field(default_factory=dict)
    idempotency_key: str = Field(min_length=16, max_length=128)
    risk: Literal["low", "medium", "high", "critical"] = "low"
    deadline_seconds: int = Field(default=300, ge=1, le=86400)
    allow_pending_approval: bool = False


_SENSITIVE_KEYS = {"token", "api_key", "secret", "password", "authorization", "cookie"}
_FALLBACK_SECRET_RE = re.compile(
    r"(?i)(sk-[a-z0-9_-]{12,}|hf_[a-z0-9]{12,}|gh[pousr]_[a-z0-9]{12,}|bearer\s+[a-z0-9._+/=-]{12,})"
)


def _redact_str(text: str) -> str:
    try:
        import ice_core
        return ice_core.redact_string(text)
    except ImportError:
        return _FALLBACK_SECRET_RE.sub("[REDACTED]", text)


def redact_dict(data: Any) -> Any:
    """Recursively redact sensitive keys and token-shaped strings before logs/audits."""
    if isinstance(data, dict):
        return {
            k: ("[REDACTED]" if any(s in str(k).lower() for s in _SENSITIVE_KEYS) else redact_dict(v))
            for k, v in data.items()
        }
    if isinstance(data, list):
        return [redact_dict(item) for item in data]
    if isinstance(data, str):
        return _redact_str(data)
    return data


class JobStore:
    """Thread-safe SQLite WAL persistent store for jobs, outbox, leases, and audits."""

    def __init__(self, db_path: Path | str | None = None) -> None:
        env_path = os.environ.get("ICE_CLOUD_DB_PATH", "").strip()
        if db_path:
            self.db_path = Path(db_path)
        elif env_path:
            self.db_path = Path(env_path)
        else:
            self.db_path = Path(__file__).resolve().parent.parent / "data" / "ice_cloud.db"
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        self._lock = threading.Lock()
        self._init_schema()

    def _connect(self) -> sqlite3.Connection:
        conn = sqlite3.connect(str(self.db_path), timeout=15.0)
        conn.row_factory = sqlite3.Row
        conn.execute("PRAGMA journal_mode=WAL;")
        conn.execute("PRAGMA synchronous=NORMAL;")
        return conn

    def _init_schema(self) -> None:
        with self._lock:
            conn = self._connect()
            try:
                conn.executescript(
                    """
                    CREATE TABLE IF NOT EXISTS jobs (
                        job_id TEXT PRIMARY KEY,
                        idempotency_key TEXT NOT NULL,
                        requester_id TEXT NOT NULL,
                        tenant_id TEXT NOT NULL,
                        brain_id TEXT NOT NULL,
                        brain_version TEXT NOT NULL,
                        intent TEXT NOT NULL,
                        input_json TEXT NOT NULL,
                        output_json TEXT,
                        status TEXT NOT NULL,
                        current_step TEXT NOT NULL DEFAULT 'queued',
                        attempt_count INTEGER NOT NULL DEFAULT 0,
                        max_attempts INTEGER NOT NULL DEFAULT 3,
                        lease_owner TEXT,
                        lease_expires_at REAL,
                        risk_level TEXT NOT NULL,
                        approval_state TEXT NOT NULL DEFAULT 'not_required',
                        error_text TEXT,
                        created_at REAL NOT NULL,
                        updated_at REAL NOT NULL,
                        deadline_at REAL NOT NULL,
                        UNIQUE (requester_id, idempotency_key)
                    );
                    CREATE TABLE IF NOT EXISTS outbox_events (
                        event_id TEXT PRIMARY KEY,
                        job_id TEXT NOT NULL,
                        event_type TEXT NOT NULL,
                        payload_json TEXT NOT NULL,
                        dispatched INTEGER NOT NULL DEFAULT 0,
                        created_at REAL NOT NULL
                    );
                    CREATE TABLE IF NOT EXISTS audit_events (
                        audit_id TEXT PRIMARY KEY,
                        job_id TEXT,
                        actor TEXT NOT NULL,
                        brain_id TEXT NOT NULL,
                        tool TEXT NOT NULL,
                        resource TEXT NOT NULL,
                        decision TEXT NOT NULL,
                        outcome TEXT NOT NULL,
                        details_json TEXT NOT NULL,
                        created_at REAL NOT NULL
                    );
                    """
                )
                conn.commit()
            finally:
                conn.close()

    def create_or_get_job(
        self,
        req: JobRequest,
        *,
        requester_id: str,
        tenant_id: str,
        brain_version: str,
    ) -> tuple[Dict[str, Any], bool]:
        """Atomically create a queued job + outbox event, or return existing on idempotency match."""
        now = time.time()
        with self._lock:
            conn = self._connect()
            try:
                existing = conn.execute(
                    "SELECT * FROM jobs WHERE requester_id = ? AND idempotency_key = ?",
                    (requester_id, req.idempotency_key),
                ).fetchone()
                if existing is not None:
                    return dict(existing), False

                initial_status = (
                    JobStatus.WAITING.value
                    if req.risk in ("high", "critical") and req.allow_pending_approval
                    else JobStatus.QUEUED.value
                )
                approval_state = (
                    "pending"
                    if req.risk in ("high", "critical") and req.allow_pending_approval
                    else "not_required"
                )
                job_id = f"job_{uuid.uuid4().hex[:12]}"
                conn.execute(
                    """
                    INSERT INTO jobs (
                        job_id, idempotency_key, requester_id, tenant_id,
                        brain_id, brain_version, intent, input_json,
                        status, current_step, attempt_count, max_attempts,
                        risk_level, approval_state, created_at, updated_at, deadline_at
                    ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, 0, 3, ?, ?, ?, ?, ?)
                    """,
                    (
                        job_id,
                        req.idempotency_key,
                        requester_id,
                        tenant_id,
                        req.brain_id,
                        brain_version,
                        req.intent,
                        json.dumps(req.input),
                        initial_status,
                        "awaiting_approval" if initial_status == JobStatus.WAITING.value else "queued",
                        req.risk,
                        approval_state,
                        now,
                        now,
                        now + req.deadline_seconds,
                    ),
                )
                conn.execute(
                    """
                    INSERT INTO outbox_events (event_id, job_id, event_type, payload_json, created_at)
                    VALUES (?, ?, 'job.queued', ?, ?)
                    """,
                    (f"evt_{uuid.uuid4().hex[:12]}", job_id, json.dumps({"intent": req.intent}), now),
                )
                conn.commit()
                row = conn.execute("SELECT * FROM jobs WHERE job_id = ?", (job_id,)).fetchone()
                return dict(row), True
            finally:
                conn.close()

    def approve_job(self, job_id: str, tenant_id: str) -> Optional[Dict[str, Any]]:
        """Approve a WAITING high-risk job and move it to QUEUED for worker execution."""
        now = time.time()
        with self._lock:
            conn = self._connect()
            try:
                row = conn.execute(
                    "SELECT * FROM jobs WHERE job_id = ? AND tenant_id = ?",
                    (job_id, tenant_id),
                ).fetchone()
                if row is None:
                    return None
                conn.execute(
                    """
                    UPDATE jobs
                    SET approval_state = 'approved',
                        status = CASE WHEN status = 'WAITING' THEN 'QUEUED' ELSE status END,
                        current_step = CASE WHEN status = 'WAITING' THEN 'queued' ELSE current_step END,
                        updated_at = ?
                    WHERE job_id = ?
                    """,
                    (now, job_id),
                )
                conn.commit()
                updated = conn.execute("SELECT * FROM jobs WHERE job_id = ?", (job_id,)).fetchone()
                return dict(updated)
            finally:
                conn.close()

    def get_job(self, job_id: str, tenant_id: Optional[str] = None) -> Optional[Dict[str, Any]]:
        with self._lock:
            conn = self._connect()
            try:
                if tenant_id is not None:
                    row = conn.execute(
                        "SELECT * FROM jobs WHERE job_id = ? AND tenant_id = ?",
                        (job_id, tenant_id),
                    ).fetchone()
                else:
                    row = conn.execute("SELECT * FROM jobs WHERE job_id = ?", (job_id,)).fetchone()
                return dict(row) if row else None
            finally:
                conn.close()

    def claim_next_job(self, worker_id: str, lease_seconds: float = 30.0) -> Optional[Dict[str, Any]]:
        """Claim either a QUEUED job or a CLAIMED/RUNNING job whose lease expired (crash recovery)."""
        now = time.time()
        with self._lock:
            conn = self._connect()
            try:
                row = conn.execute(
                    """
                    SELECT * FROM jobs
                    WHERE (status = ? OR (status IN (?, ?) AND lease_expires_at IS NOT NULL AND lease_expires_at < ?))
                      AND attempt_count < max_attempts
                    ORDER BY created_at ASC
                    LIMIT 1
                    """,
                    (JobStatus.QUEUED.value, JobStatus.CLAIMED.value, JobStatus.RUNNING.value, now),
                ).fetchone()
                if row is None:
                    return None
                new_attempts = int(row["attempt_count"]) + 1
                conn.execute(
                    """
                    UPDATE jobs
                    SET status = ?, lease_owner = ?, lease_expires_at = ?,
                        attempt_count = ?, updated_at = ?
                    WHERE job_id = ?
                    """,
                    (JobStatus.CLAIMED.value, worker_id, now + lease_seconds, new_attempts, now, row["job_id"]),
                )
                conn.commit()
                updated = conn.execute("SELECT * FROM jobs WHERE job_id = ?", (row["job_id"],)).fetchone()
                return dict(updated)
            finally:
                conn.close()

    def mark_running(self, job_id: str, step: str = "executing") -> None:
        now = time.time()
        with self._lock:
            conn = self._connect()
            try:
                conn.execute(
                    "UPDATE jobs SET status = ?, current_step = ?, updated_at = ? WHERE job_id = ?",
                    (JobStatus.RUNNING.value, step, now, job_id),
                )
                conn.commit()
            finally:
                conn.close()

    def complete_job(self, job_id: str, output: Dict[str, Any], verified: bool = True) -> None:
        now = time.time()
        status = JobStatus.VERIFIED.value if verified else JobStatus.SUCCEEDED.value
        with self._lock:
            conn = self._connect()
            try:
                conn.execute(
                    """
                    UPDATE jobs
                    SET status = ?, current_step = 'completed', output_json = ?,
                        lease_owner = NULL, lease_expires_at = NULL, updated_at = ?
                    WHERE job_id = ?
                    """,
                    (status, json.dumps(redact_dict(output)), now, job_id),
                )
                conn.commit()
            finally:
                conn.close()

    def fail_job(self, job_id: str, error_text: str) -> None:
        now = time.time()
        with self._lock:
            conn = self._connect()
            try:
                row = conn.execute("SELECT attempt_count, max_attempts FROM jobs WHERE job_id = ?", (job_id,)).fetchone()
                if row and int(row["attempt_count"]) >= int(row["max_attempts"]):
                    next_status = JobStatus.DEAD_LETTER.value
                else:
                    next_status = JobStatus.QUEUED.value
                conn.execute(
                    """
                    UPDATE jobs
                    SET status = ?, error_text = ?, lease_owner = NULL,
                        lease_expires_at = NULL, updated_at = ?
                    WHERE job_id = ?
                    """,
                    (next_status, error_text[:500], now, job_id),
                )
                conn.commit()
            finally:
                conn.close()

    def record_audit(
        self,
        *,
        job_id: Optional[str],
        actor: str,
        brain_id: str,
        tool: str,
        resource: str,
        decision: str,
        outcome: str,
        details: Optional[Dict[str, Any]] = None,
    ) -> None:
        now = time.time()
        with self._lock:
            conn = self._connect()
            try:
                conn.execute(
                    """
                    INSERT INTO audit_events (
                        audit_id, job_id, actor, brain_id, tool, resource,
                        decision, outcome, details_json, created_at
                    ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                    """,
                    (
                        f"aud_{uuid.uuid4().hex[:12]}",
                        job_id,
                        actor,
                        brain_id,
                        tool,
                        resource,
                        decision,
                        outcome,
                        json.dumps(redact_dict(details or {})),
                        now,
                    ),
                )
                conn.commit()
            finally:
                conn.close()

    def list_audit_for_job(self, job_id: str) -> List[Dict[str, Any]]:
        with self._lock:
            conn = self._connect()
            try:
                rows = conn.execute(
                    "SELECT * FROM audit_events WHERE job_id = ? ORDER BY created_at ASC",
                    (job_id,),
                ).fetchall()
                return [dict(r) for r in rows]
            finally:
                conn.close()
