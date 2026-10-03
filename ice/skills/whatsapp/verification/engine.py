"""
ice/skills/whatsapp/verification/engine.py
───────────────────────────────────────────
Evidence-based Verification Engine.

WHY DOES IT EXIST?
  Determines the final state of an operation based on available evidence.
  Never fabricates verification results.  Never treats absence of a receipt
  as automatic failure.

WHAT FAILURE DOES IT PREVENT?
  - Falsely claiming DELIVERED when only SENT evidence exists.
  - Falsely claiming READ without read-receipt evidence.
  - Treating VERIFICATION_TIMEOUT as FAILED (it is UNKNOWN, not failure).
  - Converting lack of evidence into false success.

WHAT INPUT DOES IT ACCEPT?
  An operation_id + available evidence (transport events, receipts).

WHAT OUTPUT DOES IT PRODUCE?
  A final VerificationState + the evidence supporting it.

CAN IT BE TESTED INDEPENDENTLY?  Yes — pure logic over evidence data.
"""

from __future__ import annotations

import time
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional

from loguru import logger

from ice.skills.whatsapp.models import (
    OperationState,
    VerificationState,
)
from ice.skills.whatsapp.outbox.store import OutboxStore


@dataclass
class VerificationEvidence:
    """A piece of evidence supporting a verification decision."""
    evidence_type: str        # e.g. "transport_accepted", "message_event", "receipt"
    evidence_data: Any = None
    timestamp: float = field(default_factory=time.time)
    source: str = "unknown"


@dataclass
class VerificationResult:
    """The final verification outcome for an operation."""
    operation_id: str
    final_state: OperationState
    verification_state: VerificationState
    evidence: List[VerificationEvidence] = field(default_factory=list)
    reason: str = ""
    evaluated_at: float = field(default_factory=time.time)


class VerificationEngine:
    """
    Evaluates available evidence to determine operation final state.

    Evidence hierarchy (strongest → weakest):
      1. Read receipt → READ
      2. Delivery receipt → DELIVERED
      3. Message event observed → SENT
      4. Transport accepted (message_id) → SENT (weak)
      5. No evidence within window → VERIFICATION_TIMEOUT
      6. Dispatch started but no further evidence → UNKNOWN

    Rules:
      - SENT requires transport evidence of acceptance.
      - DELIVERED requires transport evidence of delivery.
      - READ requires transport evidence of read state.
      - Absence of receipt is NOT automatic failure.
      - Never upgrade SENT → DELIVERED without evidence.
      - Never upgrade DELIVERED → READ without evidence.
    """

    def __init__(self, store: OutboxStore,
                 verification_timeout: float = 120.0):
        """
        Args:
            store: Outbox persistence layer.
            verification_timeout: Seconds to wait for evidence before
                                  VERIFICATION_TIMEOUT (default 2 minutes).
        """
        self._store = store
        self._timeout = verification_timeout

    def evaluate(
        self,
        operation_id: str,
        evidence: Optional[List[VerificationEvidence]] = None,
    ) -> VerificationResult:
        """
        Evaluate evidence for an operation and produce a final state.

        Args:
            operation_id: The operation to verify.
            evidence: List of evidence items collected so far.

        Returns:
            VerificationResult with final_state, verification_state,
            and the evidence supporting the decision.
        """
        if evidence is None:
            evidence = []

        op = self._store.find_operation(operation_id)
        if not op:
            return VerificationResult(
                operation_id=operation_id,
                final_state=OperationState.UNKNOWN,
                verification_state=VerificationState.UNKNOWN,
                reason="Operation not found",
            )

        now = time.time()
        created_at = op.get("created_at", now)
        elapsed = now - created_at

        # Classify evidence by type
        has_transport_accepted = any(
            e.evidence_type == "transport_accepted" for e in evidence
        )
        has_message_id = bool(op.get("transport_message_id"))
        has_message_event = any(
            e.evidence_type == "message_event" for e in evidence
        )
        has_delivery_receipt = any(
            e.evidence_type == "delivery_receipt" for e in evidence
        )
        has_read_receipt = any(
            e.evidence_type == "read_receipt" for e in evidence
        )

        # ── Evaluate from strongest to weakest ────────────────────────────

        if has_read_receipt:
            return VerificationResult(
                operation_id=operation_id,
                final_state=OperationState.READ,
                verification_state=VerificationState.READ,
                evidence=evidence,
                reason="Read receipt observed",
            )

        if has_delivery_receipt:
            return VerificationResult(
                operation_id=operation_id,
                final_state=OperationState.DELIVERED,
                verification_state=VerificationState.DELIVERED,
                evidence=evidence,
                reason="Delivery receipt observed",
            )

        if has_message_event:
            return VerificationResult(
                operation_id=operation_id,
                final_state=OperationState.SENT,
                verification_state=VerificationState.SENT,
                evidence=evidence,
                reason="Message event observed (local confirmation)",
            )

        if has_message_id or has_transport_accepted:
            # Transport accepted but no further evidence yet.
            # If within timeout window, stay in observation.
            if elapsed < self._timeout:
                return VerificationResult(
                    operation_id=operation_id,
                    final_state=OperationState.MESSAGE_ID_OBTAINED,
                    verification_state=VerificationState.MESSAGE_ID_OBTAINED,
                    evidence=evidence,
                    reason="Transport accepted, awaiting confirmation events",
                )
            else:
                # Timeout — we have weak evidence of acceptance
                # Do NOT mark as FAILED. Mark as SENT (weak evidence).
                return VerificationResult(
                    operation_id=operation_id,
                    final_state=OperationState.SENT,
                    verification_state=VerificationState.SENT,
                    evidence=evidence,
                    reason=(
                        "Transport accepted but no confirmation event within "
                        f"{self._timeout}s. Assuming SENT based on "
                        "transport acceptance."
                    ),
                )

        # ── No evidence at all ────────────────────────────────────────────
        if elapsed > self._timeout:
            return VerificationResult(
                operation_id=operation_id,
                final_state=OperationState.VERIFICATION_TIMEOUT,
                verification_state=VerificationState.VERIFICATION_TIMEOUT,
                evidence=evidence,
                reason=(
                    f"No verification evidence within {self._timeout}s. "
                    "This is NOT automatic failure — operation outcome "
                    "is unknown."
                ),
            )

        return VerificationResult(
            operation_id=operation_id,
            final_state=OperationState.UNKNOWN,
            verification_state=VerificationState.UNKNOWN,
            evidence=evidence,
            reason="Insufficient evidence to determine outcome",
        )

    def apply_result(self, result: VerificationResult) -> None:
        """Persist the verification result to the operation store."""
        self._store.update_operation_state(
            result.operation_id,
            result.final_state,
            verification_state=result.verification_state.value,
            last_evidence=result.reason,
        )
        logger.info(
            f"[Verification] op={result.operation_id[:8]}… → "
            f"{result.final_state.value} ({result.reason})"
        )
