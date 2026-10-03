"""
ice/skills/whatsapp/outbox/worker.py
─────────────────────────────────────
Outbox Worker: dispatches pending operations through the transport.

WHY DOES IT EXIST?
  Ensures that every WhatsApp write is dispatched exactly-once (or
  reconciled on crash) through the Transactional Outbox pattern.

WHAT FAILURE DOES IT PREVENT?
  - Direct transport calls bypassing the outbox.
  - Blind retries after crash (reconciles UNKNOWN operations first).
  - Infinite retry loops (bounded exponential backoff, max attempts).
  - Duplicate sends (idempotency key reconciliation).

CAN IT BE TESTED INDEPENDENTLY?  Yes — inject mock transport + in-memory DB.
"""

from __future__ import annotations

import asyncio
import random
import time
from typing import Any, Dict, Optional

from loguru import logger

from ice.skills.whatsapp.models import (
    OperationState,
    OperationType,
    RecoveryLevel,
    VerificationState,
)
from ice.skills.whatsapp.operations.lifecycle import (
    InvalidTransitionError,
    is_retryable,
    needs_reconciliation,
    validate_transition,
)
from ice.skills.whatsapp.outbox.store import OutboxStore


# Backoff schedule (seconds) — bounded exponential with jitter
_BACKOFF_SCHEDULE = [1, 2, 4, 8, 16, 30, 60]


def _next_backoff(attempt: int) -> float:
    """Bounded exponential backoff with jitter."""
    idx = min(attempt, len(_BACKOFF_SCHEDULE) - 1)
    base = _BACKOFF_SCHEDULE[idx]
    jitter = random.uniform(0, base * 0.3)
    return base + jitter


class OutboxWorker:
    """
    Processes outbox records by dispatching them through the transport.

    Lifecycle per record:
      1. Check idempotency key — reconcile if already dispatched
      2. Transition to DISPATCHING
      3. Call transport.send_text / send_media
      4. Record TRANSPORT_ACCEPTED + message_id
      5. On failure → FAILED_RETRYABLE (with backoff) or FAILED_PERMANENT
      6. On crash → UNKNOWN → RECONCILIATION_REQUIRED on next startup
    """

    def __init__(self, store: OutboxStore, transport):
        """
        Args:
            store: Outbox persistence layer.
            transport: A WhatsAppTransport implementation.
        """
        self._store = store
        self._transport = transport

    # ── Startup reconciliation ────────────────────────────────────────────

    async def reconcile_on_startup(self) -> int:
        """
        Called on ICE restart.  Find operations in UNKNOWN / DISPATCHING /
        RECONCILIATION_REQUIRED and attempt to determine their true state
        before any new dispatch.

        Returns the number of operations reconciled.
        """
        uncertain = self._store.find_reconciliation_required()
        reconciled = 0

        for op_dict in uncertain:
            op_id = op_dict["operation_id"]
            transport_msg_id = op_dict.get("transport_message_id")
            current_state = op_dict.get("state", "UNKNOWN")

            logger.info(
                f"[OutboxWorker] Reconciling op={op_id[:8]}… "
                f"state={current_state} msg_id={transport_msg_id}"
            )

            # If we have a transport message ID, ask the transport
            if transport_msg_id:
                try:
                    msg = await self._transport.get_message(transport_msg_id)
                    if msg:
                        # Message was accepted — mark as SENT at minimum
                        self._store.update_operation_state(
                            op_id,
                            OperationState.SENT,
                            last_evidence="reconciliation_found_message",
                            transport_message_id=transport_msg_id,
                        )
                        reconciled += 1
                        continue
                except Exception:
                    pass

            # No evidence — mark as UNKNOWN (do NOT auto-retry)
            self._store.update_operation_state(
                op_id,
                OperationState.UNKNOWN,
                last_evidence="reconciliation_no_evidence",
            )
            reconciled += 1

        if reconciled:
            logger.info(
                f"[OutboxWorker] Reconciled {reconciled} uncertain operations."
            )
        return reconciled

    # ── Main dispatch loop ────────────────────────────────────────────────

    async def process_pending(self) -> int:
        """
        Process all pending outbox records.
        Returns the number of operations dispatched.
        """
        pending = self._store.get_pending()
        dispatched = 0

        for record in pending:
            op_id = record["operation_id"]
            outbox_id = record["outbox_id"]
            idempotency_key = record["idempotency_key"]

            # ── Idempotency check ─────────────────────────────────────────
            existing = self._store.find_by_idempotency_key(idempotency_key)
            if existing and existing["state"] in (
                "SENT", "DELIVERED", "READ",
                "TRANSPORT_ACCEPTED", "MESSAGE_ID_OBTAINED",
            ):
                logger.info(
                    f"[OutboxWorker] op={op_id[:8]}… already dispatched "
                    f"(state={existing['state']}). Skipping."
                )
                self._store.update_outbox_state(
                    outbox_id, OperationState.SENT
                )
                continue

            # ── Reconciliation check ──────────────────────────────────────
            op_dict = self._store.find_operation(op_id)
            if op_dict and op_dict["state"] in ("UNKNOWN", "RECONCILIATION_REQUIRED"):
                logger.warning(
                    f"[OutboxWorker] op={op_id[:8]}… needs reconciliation. "
                    f"Skipping automatic dispatch."
                )
                continue

            # ── Dispatch ──────────────────────────────────────────────────
            attempt = record.get("attempt_count", 0) + 1

            try:
                # Transition to DISPATCHING
                self._store.update_operation_state(
                    op_id,
                    OperationState.DISPATCHING,
                    last_evidence="dispatch_started",
                    attempt_count=attempt,
                )
                self._store.update_outbox_state(
                    outbox_id, OperationState.DISPATCHING,
                    attempt_count=attempt,
                )

                # Get the full operation to determine type
                op = self._store.find_operation(op_id)
                op_type = op.get("type", "SEND_TEXT") if op else "SEND_TEXT"
                recipient = record.get("recipient_jid", "")

                # Perform the actual transport call
                message_id = await self._dispatch_to_transport(
                    op_type, recipient, op
                )

                # ── Success: TRANSPORT_ACCEPTED → MESSAGE_ID_OBTAINED ─────
                self._store.update_operation_state(
                    op_id,
                    OperationState.TRANSPORT_ACCEPTED,
                    transport_message_id=message_id,
                    last_evidence="transport_accepted",
                )
                self._store.update_operation_state(
                    op_id,
                    OperationState.MESSAGE_ID_OBTAINED,
                    last_evidence=f"message_id={message_id}",
                )
                self._store.update_outbox_state(
                    outbox_id, OperationState.MESSAGE_ID_OBTAINED
                )
                dispatched += 1

                logger.info(
                    f"[OutboxWorker] ✓ Dispatched op={op_id[:8]}… "
                    f"msg_id={message_id}"
                )

            except Exception as e:
                error_str = str(e)
                logger.error(
                    f"[OutboxWorker] ✗ Dispatch failed op={op_id[:8]}…: "
                    f"{error_str}"
                )

                # Determine if retryable
                if self._is_retryable_error(e) and attempt < 5:
                    backoff = _next_backoff(attempt)
                    next_at = time.time() + backoff
                    self._store.update_operation_state(
                        op_id,
                        OperationState.FAILED_RETRYABLE,
                        last_error=error_str,
                        attempt_count=attempt,
                    )
                    self._store.update_outbox_state(
                        outbox_id, OperationState.FAILED_RETRYABLE,
                        attempt_count=attempt,
                        next_attempt_at=next_at,
                    )
                else:
                    self._store.update_operation_state(
                        op_id,
                        OperationState.FAILED_PERMANENT,
                        last_error=error_str,
                        attempt_count=attempt,
                    )
                    self._store.update_outbox_state(
                        outbox_id, OperationState.FAILED_PERMANENT
                    )

        return dispatched

    # ── Transport dispatch ────────────────────────────────────────────────

    async def _dispatch_to_transport(
        self, op_type: str, recipient: str, op_dict: Optional[Dict]
    ) -> str:
        """
        Call the appropriate transport method.
        Returns the message_id from the transport.
        """
        if op_type == "SEND_TEXT":
            text = ""
            if op_dict and op_dict.get("payload_hash"):
                # Text is stored via the intent, not in the operation
                # The caller must pass it through — for now use a placeholder
                pass
            # In the real implementation, the payload text is retrieved
            # from an intent cache or passed alongside the outbox record.
            text = "{{payload_text}}"  # placeholder — wired by SkillKernel
            return await self._transport.send_text(recipient, text)

        elif op_type == "SEND_MEDIA":
            return await self._transport.send_media(
                recipient, "{{media_path}}", caption=None
            )

        elif op_type == "REACT":
            await self._transport.react("{{message_id}}", "{{reaction}}")
            return "react_ok"

        else:
            raise ValueError(f"Unsupported operation type: {op_type}")

    @staticmethod
    def _is_retryable_error(e: Exception) -> bool:
        """Determine if an error is retryable."""
        error_name = type(e).__name__
        non_retryable = {
            "TransportAuthError",
            "TransportProtocolError",
            "CompilationError",
            "InvalidTransitionError",
            "ValueError",
        }
        return error_name not in non_retryable
