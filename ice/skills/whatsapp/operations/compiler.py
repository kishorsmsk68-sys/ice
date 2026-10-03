"""
ice/skills/whatsapp/operations/compiler.py
───────────────────────────────────────────
The Action Compiler: converts high-level Intent into a deterministic
Operation record ready for the Transactional Outbox.

WHY DOES IT EXIST?
  The LLM must never decide the low-level execution steps.  This module
  performs: resolve recipient → resolve media → validate → check capability
  → create operation → create idempotency key → write outbox record.

WHAT FAILURE DOES IT PREVENT?
  - AI directly calling transport (architecture violation).
  - Missing policy/capability checks before dispatch.
  - Duplicate sends (idempotency key computed deterministically).
  - Skipped outbox (every write goes through here).

CAN IT BE TESTED INDEPENDENTLY?  Yes — inject mock repos/resolver/registry.
"""

from __future__ import annotations

import hashlib
import time
import uuid
from typing import Optional, Tuple

from loguru import logger

from ice.skills.whatsapp.models import (
    CapabilityContract,
    ConfidenceBand,
    ContactCandidate,
    Intent,
    Operation,
    OperationState,
    OperationType,
    OutboxRecord,
    PolicyDecision,
    generate_idempotency_key,
)
from ice.skills.whatsapp.operations.lifecycle import transition


class CompilationError(Exception):
    """Raised when the Action Compiler cannot produce a valid operation."""
    pass


class ActionCompiler:
    """
    Deterministic pipeline that converts Intent → Operation + OutboxRecord.

    Pipeline:
      1. Validate intent
      2. Resolve contact (via ContactResolver)
      3. Check capability (via CapabilityRegistry)
      4. Evaluate policy (via PolicyEngine)
      5. Resolve & validate media (if applicable)
      6. Compute payload hash + idempotency key
      7. Create Operation + OutboxRecord
    """

    def __init__(self, contact_resolver, capability_registry, policy_engine,
                 media_manager=None):
        self._contacts = contact_resolver
        self._capabilities = capability_registry
        self._policy = policy_engine
        self._media = media_manager

    def compile(
        self, intent: Intent
    ) -> Tuple[Operation, OutboxRecord, Optional[ContactCandidate]]:
        """
        Compile an intent into an Operation + OutboxRecord.

        Returns:
            (operation, outbox_record, resolved_contact)

        Raises:
            CompilationError on validation/policy/capability failure.
        """
        # ── 1. Validate intent ────────────────────────────────────────────
        if not intent.intent_type:
            raise CompilationError("Missing intent_type")
        if not intent.target and intent.intent_type in (
            OperationType.SEND_TEXT,
            OperationType.SEND_MEDIA,
            OperationType.REACT,
        ):
            raise CompilationError("Write operations require a target")

        # ── 2. Map intent type to capability name ─────────────────────────
        capability_name = self._intent_to_capability(intent.intent_type)

        # ── 3. Check capability ───────────────────────────────────────────
        try:
            self._capabilities.check(capability_name)
        except Exception as e:
            raise CompilationError(
                f"Capability '{capability_name}' unavailable: {e}"
            )

        capability = self._capabilities.get(capability_name)

        # ── 4. Resolve contact ────────────────────────────────────────────
        resolved_contact: Optional[ContactCandidate] = None
        recipient_jid = ""

        if intent.target:
            target_name = intent.target.get("name", "")
            target_phone = intent.target.get("phone", "")
            target_jid = intent.target.get("jid", "")

            if target_jid:
                # Direct JID provided (e.g. from CLI structured request)
                recipient_jid = target_jid
            else:
                candidates, confidence = self._contacts.resolve(
                    name=target_name, phone=target_phone
                )

                if confidence == ConfidenceBand.LOW or not candidates:
                    raise CompilationError(
                        f"Cannot resolve contact '{target_name}'. "
                        f"No match or too ambiguous."
                    )

                if confidence == ConfidenceBand.MEDIUM:
                    # Multiple plausible candidates — architecture requires
                    # we ASK the user, never silently guess.
                    names = [c.display_name for c in candidates[:5]]
                    raise CompilationError(
                        f"Ambiguous contact '{target_name}'. "
                        f"Candidates: {names}. Please clarify."
                    )

                # HIGH confidence — single best candidate
                resolved_contact = candidates[0]
                recipient_jid = resolved_contact.jid

        # ── 5. Evaluate policy ────────────────────────────────────────────
        if resolved_contact and capability:
            decision = self._policy.evaluate(
                intent, resolved_contact, capability
            )
            if decision == PolicyDecision.DENY:
                raise CompilationError("Policy denied this operation")
            # REQUIRE_CONFIRMATION is handled by the caller (sets
            # WAITING_CONFIRMATION state).

        # ── 6. Resolve & validate media ───────────────────────────────────
        media_hash: Optional[str] = None
        if intent.intent_type == OperationType.SEND_MEDIA:
            payload = intent.payload or {}
            media_path = payload.get("media_path", "")
            if not media_path:
                raise CompilationError("SEND_MEDIA requires media_path")
            if self._media:
                media_hash = self._media.compute_hash(media_path)
                # Deduplication check happens inside media manager

        # ── 7. Compute payload hash + idempotency key ─────────────────────
        payload_str = str(intent.payload or {})
        payload_hash = hashlib.sha256(payload_str.encode()).hexdigest()

        operation_id = str(uuid.uuid4())
        idempotency_key = generate_idempotency_key(
            operation_id=operation_id,
            normalized_recipient=recipient_jid,
            normalized_payload=payload_str,
            media_hash=media_hash,
        )

        # ── 8. Create Operation ───────────────────────────────────────────
        now = time.time()
        operation = Operation(
            operation_id=operation_id,
            type=intent.intent_type,
            target=recipient_jid,
            state=OperationState.CREATED,
            idempotency_key=idempotency_key,
            payload_hash=payload_hash,
            created_at=now,
            updated_at=now,
        )

        # Move to VALIDATING (deterministic transition)
        transition(operation, OperationState.VALIDATING)

        # Check if policy requires confirmation
        policy_decision = PolicyDecision.ALLOW
        if resolved_contact and capability:
            policy_decision = self._policy.evaluate(
                intent, resolved_contact, capability
            )

        if policy_decision == PolicyDecision.REQUIRE_CONFIRMATION:
            transition(operation, OperationState.WAITING_CONFIRMATION)
        else:
            transition(operation, OperationState.READY)

        # ── 9. Create OutboxRecord ────────────────────────────────────────
        outbox_record = OutboxRecord(
            outbox_id=str(uuid.uuid4()),
            operation_id=operation_id,
            idempotency_key=idempotency_key,
            recipient_jid=recipient_jid,
            payload_hash=payload_hash,
            state=operation.state,
            created_at=now,
        )

        logger.info(
            f"[ActionCompiler] Compiled intent={intent.intent_type.value} "
            f"→ op={operation_id[:8]}… state={operation.state.value}"
        )
        return operation, outbox_record, resolved_contact

    @staticmethod
    def _intent_to_capability(intent_type: OperationType) -> str:
        """Map OperationType → capability registry key."""
        mapping = {
            OperationType.SEND_TEXT: "TEXT_SEND",
            OperationType.SEND_MEDIA: "IMAGE_SEND",  # refined by media type
            OperationType.REACT: "REACTION",
            OperationType.SEARCH_MESSAGES: "MESSAGE_SEARCH",
            OperationType.FIND_CONTACT: "CONTACT_LOOKUP",
            OperationType.GET_CHAT: "CONTACT_LOOKUP",
            OperationType.GET_MESSAGE: "MESSAGE_SEARCH",
            OperationType.GET_STATUS: "CONTACT_LOOKUP",
            OperationType.GET_CAPABILITIES: "CONTACT_LOOKUP",
        }
        return mapping.get(intent_type, "TEXT_SEND")
