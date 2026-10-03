"""
ice/skills/whatsapp/models.py
─────────────────────────────
Canonical data models for the ICE WhatsApp Skill V10.

WHY DOES IT EXIST?
  Provides a single source of truth for all enums, states, and data
  structures used across the skill.  Every other module imports from here
  instead of inventing its own representations.

WHAT FAILURE DOES IT PREVENT?
  Inconsistent state names, mismatched field types, and implicit coupling
  between modules.

CAN IT BE TESTED INDEPENDENTLY?  Yes — pure data definitions, no I/O.
"""

from __future__ import annotations

import hashlib
import time
import uuid
from dataclasses import dataclass, field
from enum import Enum, auto
from typing import Any, Dict, List, Optional


# ── Operation Types ──────────────────────────────────────────────────────────

class OperationType(Enum):
    """High-level intents the skill can execute."""
    SEND_TEXT = "SEND_TEXT"
    SEND_MEDIA = "SEND_MEDIA"
    SEND_VOICE_NOTE = "SEND_VOICE_NOTE"
    OPEN_CHAT = "OPEN_CHAT"
    REACT = "REACT"
    SEARCH_MESSAGES = "SEARCH_MESSAGES"
    FIND_CONTACT = "FIND_CONTACT"
    GET_CHAT = "GET_CHAT"
    GET_MESSAGE = "GET_MESSAGE"
    GET_STATUS = "GET_STATUS"
    GET_CAPABILITIES = "GET_CAPABILITIES"


# ── Operation State Machine ─────────────────────────────────────────────────

class OperationState(Enum):
    """
    Lifecycle states for every WhatsApp write operation.
    Not every operation must traverse every state.
    """
    # ── Forward path ──
    CREATED = "CREATED"
    VALIDATING = "VALIDATING"
    WAITING_CONFIRMATION = "WAITING_CONFIRMATION"
    READY = "READY"
    DISPATCHING = "DISPATCHING"
    TRANSPORT_ACCEPTED = "TRANSPORT_ACCEPTED"
    MESSAGE_ID_OBTAINED = "MESSAGE_ID_OBTAINED"
    LOCAL_EVENT_OBSERVED = "LOCAL_EVENT_OBSERVED"
    EVIDENCE_EVALUATION = "EVIDENCE_EVALUATION"

    # ── Failure / terminal branches ──
    VALIDATION_FAILED = "VALIDATION_FAILED"
    POLICY_DENIED = "POLICY_DENIED"
    CAPABILITY_UNAVAILABLE = "CAPABILITY_UNAVAILABLE"
    FAILED_RETRYABLE = "FAILED_RETRYABLE"
    FAILED_PERMANENT = "FAILED_PERMANENT"
    CANCELLED = "CANCELLED"
    EXPIRED = "EXPIRED"
    UNKNOWN = "UNKNOWN"
    RECONCILIATION_REQUIRED = "RECONCILIATION_REQUIRED"
    VERIFICATION_TIMEOUT = "VERIFICATION_TIMEOUT"

    # ── Final verified states ──
    SENT = "SENT"
    DELIVERED = "DELIVERED"
    READ = "READ"


# Valid state transitions — deterministic, not decided by the LLM.
VALID_TRANSITIONS: Dict[OperationState, List[OperationState]] = {
    OperationState.CREATED: [OperationState.VALIDATING],
    OperationState.VALIDATING: [
        OperationState.WAITING_CONFIRMATION,
        OperationState.READY,
        OperationState.VALIDATION_FAILED,
        OperationState.POLICY_DENIED,
        OperationState.CAPABILITY_UNAVAILABLE,
    ],
    OperationState.WAITING_CONFIRMATION: [
        OperationState.READY,
        OperationState.CANCELLED,
        OperationState.EXPIRED,
    ],
    OperationState.READY: [OperationState.DISPATCHING],
    OperationState.DISPATCHING: [
        OperationState.TRANSPORT_ACCEPTED,
        OperationState.FAILED_RETRYABLE,
        OperationState.FAILED_PERMANENT,
        OperationState.UNKNOWN,
    ],
    OperationState.TRANSPORT_ACCEPTED: [
        OperationState.MESSAGE_ID_OBTAINED,
        OperationState.UNKNOWN,
    ],
    OperationState.MESSAGE_ID_OBTAINED: [
        OperationState.LOCAL_EVENT_OBSERVED,
        OperationState.VERIFICATION_TIMEOUT,
        OperationState.UNKNOWN,
    ],
    OperationState.LOCAL_EVENT_OBSERVED: [
        OperationState.EVIDENCE_EVALUATION,
        OperationState.VERIFICATION_TIMEOUT,
    ],
    OperationState.EVIDENCE_EVALUATION: [
        OperationState.SENT,
        OperationState.DELIVERED,
        OperationState.READ,
        OperationState.FAILED_PERMANENT,
        OperationState.UNKNOWN,
        OperationState.VERIFICATION_TIMEOUT,
    ],
    OperationState.UNKNOWN: [OperationState.RECONCILIATION_REQUIRED],
    OperationState.RECONCILIATION_REQUIRED: [
        OperationState.READY,        # safe to retry
        OperationState.SENT,         # found verified
        OperationState.DELIVERED,
        OperationState.READ,
        OperationState.FAILED_PERMANENT,
        OperationState.UNKNOWN,      # still uncertain
    ],
    OperationState.FAILED_RETRYABLE: [
        OperationState.READY,        # retry
        OperationState.FAILED_PERMANENT,  # max retries
    ],
    # Terminal states — no transitions out
    OperationState.SENT: [],
    OperationState.DELIVERED: [],
    OperationState.READ: [],
    OperationState.VALIDATION_FAILED: [],
    OperationState.POLICY_DENIED: [],
    OperationState.CAPABILITY_UNAVAILABLE: [],
    OperationState.FAILED_PERMANENT: [],
    OperationState.CANCELLED: [],
    OperationState.EXPIRED: [],
    OperationState.VERIFICATION_TIMEOUT: [],
}

TERMINAL_STATES = {
    s for s, targets in VALID_TRANSITIONS.items() if not targets
}


# ── Verification States ─────────────────────────────────────────────────────

class VerificationState(Enum):
    """Evidence-based verification outcomes."""
    PENDING = "PENDING"
    REQUESTED = "REQUESTED"
    TRANSPORT_ACCEPTED = "TRANSPORT_ACCEPTED"
    MESSAGE_ID_OBTAINED = "MESSAGE_ID_OBTAINED"
    LOCAL_EVENT_OBSERVED = "LOCAL_EVENT_OBSERVED"
    RECEIPT_OBSERVED = "RECEIPT_OBSERVED"
    SENT = "SENT"
    DELIVERED = "DELIVERED"
    READ = "READ"
    FAILED = "FAILED"
    UNKNOWN = "UNKNOWN"
    VERIFICATION_TIMEOUT = "VERIFICATION_TIMEOUT"


# ── Transport Health States ──────────────────────────────────────────────────

class TransportHealth(Enum):
    HEALTHY = "HEALTHY"
    DEGRADED = "DEGRADED"
    INCOMPATIBLE = "INCOMPATIBLE"
    AUTH_REQUIRED = "AUTH_REQUIRED"
    OFFLINE = "OFFLINE"


class TransportConnectionState(Enum):
    DISCONNECTED = "DISCONNECTED"
    CONNECTING = "CONNECTING"
    AUTHENTICATING = "AUTHENTICATING"
    ONLINE = "ONLINE"
    DEGRADED = "DEGRADED"
    OFFLINE = "OFFLINE"


# ── Capability States ────────────────────────────────────────────────────────

class CapabilityState(Enum):
    UNSUPPORTED = "UNSUPPORTED"
    EXPERIMENTAL = "EXPERIMENTAL"
    TESTING = "TESTING"
    VERIFIED = "VERIFIED"
    DEGRADED = "DEGRADED"


# ── Message Direction & Types ────────────────────────────────────────────────

class MessageDirection(Enum):
    INCOMING = "INCOMING"
    OUTGOING = "OUTGOING"


class MessageType(Enum):
    TEXT = "TEXT"
    IMAGE = "IMAGE"
    VIDEO = "VIDEO"
    AUDIO = "AUDIO"
    DOCUMENT = "DOCUMENT"
    STICKER = "STICKER"
    REACTION = "REACTION"
    LOCATION = "LOCATION"
    CONTACT_CARD = "CONTACT_CARD"
    POLL = "POLL"
    UNKNOWN = "UNKNOWN"


class MessageStatus(Enum):
    """WhatsApp message delivery status."""
    PENDING = "PENDING"
    SENT = "SENT"
    DELIVERED = "DELIVERED"
    READ = "READ"
    FAILED = "FAILED"
    DELETED = "DELETED"


# ── Recovery Levels ──────────────────────────────────────────────────────────

class RecoveryLevel(Enum):
    LOCAL_RECONCILIATION = 0
    RETRY_OPERATION = 1
    REFRESH_SESSION = 2
    RECONNECT_TRANSPORT = 3
    REBUILD_TRANSPORT = 4
    DEGRADED_MODE = 5
    USER_INTERVENTION = 6


# ── Confidence / Policy ─────────────────────────────────────────────────────

class ConfidenceBand(Enum):
    """
    Engineering policy thresholds — NOT mathematical probabilities.
    Must be tuned against benchmark data.
    """
    HIGH = "HIGH"
    MEDIUM = "MEDIUM"
    LOW = "LOW"


class PolicyDecision(Enum):
    ALLOW = "ALLOW"
    REQUIRE_CONFIRMATION = "REQUIRE_CONFIRMATION"
    DENY = "DENY"


# ── Data Classes ─────────────────────────────────────────────────────────────

@dataclass
class Intent:
    """Structured intent produced by the LLM or CLI/MCP."""
    intent_type: OperationType
    target: Optional[Dict[str, Any]] = None
    payload: Optional[Dict[str, Any]] = None
    source: str = "unknown"  # "voice", "gui", "cli", "mcp"
    request_id: str = field(default_factory=lambda: str(uuid.uuid4()))
    created_at: float = field(default_factory=time.time)


@dataclass
class ContactCandidate:
    """A candidate contact from the resolution pipeline."""
    jid: str
    display_name: str
    normalized_name: str
    phone: Optional[str] = None
    aliases: Optional[List[str]] = None
    is_group: bool = False

    # Scoring features — configurable weights
    exact_name_score: float = 0.0
    normalized_name_score: float = 0.0
    alias_score: float = 0.0
    phone_score: float = 0.0
    recent_chat_score: float = 0.0
    context_score: float = 0.0
    group_context_score: float = 0.0

    @property
    def total_score(self) -> float:
        return (
            self.exact_name_score
            + self.normalized_name_score
            + self.alias_score
            + self.phone_score
            + self.recent_chat_score
            + self.context_score
            + self.group_context_score
        )


@dataclass
class CapabilityContract:
    """Feature contract for a WhatsApp capability."""
    name: str
    supported: bool = False
    verified: bool = False
    requires_online: bool = True
    requires_confirmation: bool = False  # policy-dependent
    requires_media: bool = False
    retryable: bool = True
    reversible: bool = False
    verification_method: str = ""
    transport_requirements: Optional[List[str]] = None
    fallback: Optional[str] = None
    test_status: CapabilityState = CapabilityState.UNSUPPORTED


@dataclass
class Operation:
    """A tracked WhatsApp operation passing through the outbox."""
    operation_id: str = field(default_factory=lambda: str(uuid.uuid4()))
    type: OperationType = OperationType.SEND_TEXT
    target: str = ""
    state: OperationState = OperationState.CREATED
    verification_state: VerificationState = VerificationState.PENDING
    transport_message_id: Optional[str] = None
    idempotency_key: Optional[str] = None
    payload_hash: Optional[str] = None
    last_evidence: Optional[str] = None
    last_error: Optional[str] = None
    attempt_count: int = 0
    max_attempts: int = 5
    created_at: float = field(default_factory=time.time)
    updated_at: float = field(default_factory=time.time)

    def is_terminal(self) -> bool:
        return self.state in TERMINAL_STATES


@dataclass
class OutboxRecord:
    """A record in the transactional outbox."""
    outbox_id: str = field(default_factory=lambda: str(uuid.uuid4()))
    operation_id: str = ""
    idempotency_key: str = ""
    recipient_jid: str = ""
    payload_hash: str = ""
    state: OperationState = OperationState.CREATED
    attempt_count: int = 0
    next_attempt_at: float = 0.0
    created_at: float = field(default_factory=time.time)


# ── Idempotency Key Generation ──────────────────────────────────────────────

def generate_idempotency_key(
    operation_id: str,
    normalized_recipient: str,
    normalized_payload: str,
    media_hash: Optional[str] = None,
) -> str:
    """
    Deterministic idempotency key.
    SHA256(operation_id + recipient + payload + media_hash).
    """
    parts = [operation_id, normalized_recipient, normalized_payload]
    if media_hash:
        parts.append(media_hash)
    raw = "+".join(parts)
    return hashlib.sha256(raw.encode("utf-8")).hexdigest()
