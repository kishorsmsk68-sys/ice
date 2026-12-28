"""
ice/skills/whatsapp/outbox/store.py
────────────────────────────────────
Transactional Outbox persistence layer.

WHY DOES IT EXIST?
  Every external WhatsApp write operation must pass through the Outbox.
  This module persists operations and outbox records in SQLite, ensuring
  that no send is performed without a durable record.

WHAT FAILURE DOES IT PREVENT?
  - Lost operations (operation is persisted before dispatch).
  - Duplicate sends after crash (idempotency key check before dispatch).
  - Orphaned outbox entries (atomic operation + outbox write).

CAN IT BE TESTED INDEPENDENTLY?  Yes — uses in-memory Database.
"""

from __future__ import annotations

import time
from typing import Dict, List, Optional, Tuple

from loguru import logger

from ice.skills.whatsapp.models import (
    Operation,
    OperationState,
    OutboxRecord,
)
from ice.skills.whatsapp.state.database import Database
from ice.skills.whatsapp.state.repositories import OperationRepo, OutboxRepo


class OutboxStore:
    """
    Atomic persistence for Operation + OutboxRecord pairs.
    Enforces the rule: never dispatch without an outbox record.
    """

    def __init__(self, db: Database):
        self._db = db
        self._ops = OperationRepo(db)
        self._outbox = OutboxRepo(db)

    def submit(self, operation: Operation, outbox_record: OutboxRecord) -> bool:
        """
        Atomically persist an operation and its outbox record.
        If the idempotency key already exists, this is a no-op (safe).

        Returns:
            ``True`` when a new operation was stored and ``False`` when the
            request was already present.  Callers must not dispatch when this
            returns ``False``.
        """
        existing = self._ops.find_by_idempotency_key(
            operation.idempotency_key or ""
        )
        if existing:
            logger.info(
                f"[OutboxStore] Idempotency key already exists for "
                f"op={existing['operation_id'][:8]}… — skipping duplicate."
            )
            return False

        with self._db.transaction() as conn:
            now = time.time()
            conn.execute(
                "INSERT INTO operations"
                "(operation_id, type, target, state, verification_state,"
                " idempotency_key, payload_hash, created_at, updated_at)"
                " VALUES (?, ?, ?, ?, 'PENDING', ?, ?, ?, ?)",
                (
                    operation.operation_id,
                    operation.type.value,
                    operation.target,
                    operation.state.value,
                    operation.idempotency_key,
                    operation.payload_hash,
                    operation.created_at,
                    now,
                ),
            )
            conn.execute(
                "INSERT INTO outbox"
                "(outbox_id, operation_id, idempotency_key, recipient_jid,"
                " payload_hash, state, created_at)"
                " VALUES (?, ?, ?, ?, ?, ?, ?)",
                (
                    outbox_record.outbox_id,
                    outbox_record.operation_id,
                    outbox_record.idempotency_key,
                    outbox_record.recipient_jid,
                    outbox_record.payload_hash,
                    outbox_record.state.value,
                    outbox_record.created_at,
                ),
            )

        logger.info(
            f"[OutboxStore] Submitted op={operation.operation_id[:8]}… "
            f"state={operation.state.value}"
        )
        return True

    def get_pending(self) -> List[Dict]:
        """Get outbox records ready for dispatch."""
        return self._outbox.find_ready(now=time.time())

    def update_operation_state(
        self, operation_id: str, state: OperationState, **extra
    ) -> None:
        """Update operation state with extra fields (last_evidence, etc.)."""
        self._ops.update_state(operation_id, state.value, **extra)

    def update_outbox_state(
        self, outbox_id: str, state: OperationState,
        attempt_count: Optional[int] = None,
        next_attempt_at: Optional[float] = None,
    ) -> None:
        self._outbox.update_state(
            outbox_id, state.value, attempt_count, next_attempt_at
        )

    def find_operation(self, operation_id: str) -> Optional[Dict]:
        return self._ops.find_by_id(operation_id)

    def find_by_idempotency_key(self, key: str) -> Optional[Dict]:
        return self._ops.find_by_idempotency_key(key)

    def find_reconciliation_required(self) -> List[Dict]:
        """Find all operations needing reconciliation (UNKNOWN, DISPATCHING after crash)."""
        return self._ops.find_reconciliation_required()
