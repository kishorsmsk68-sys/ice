"""
ice/skills/whatsapp/operations/lifecycle.py
────────────────────────────────────────────
Operation state-machine enforcement.

WHY DOES IT EXIST?
  Guarantees that every Operation follows the V10 state machine.
  Invalid transitions are rejected with an explicit error rather than
  silently corrupting operation state.

WHAT FAILURE DOES IT PREVENT?
  - An operation jumping from CREATED straight to SENT (skipping policy,
    capability check, outbox).
  - A FAILED_PERMANENT operation being silently retried forever.
  - A crash-after-dispatch producing duplicate sends (forces UNKNOWN →
    RECONCILIATION_REQUIRED → evidence check).

CAN IT BE TESTED INDEPENDENTLY?  Yes — pure logic, no I/O.
"""

from __future__ import annotations

from ice.skills.whatsapp.models import (
    VALID_TRANSITIONS,
    TERMINAL_STATES,
    Operation,
    OperationState,
)


class InvalidTransitionError(Exception):
    """Raised when an operation attempts a state transition not in the graph."""

    def __init__(self, current: OperationState, target: OperationState):
        self.current = current
        self.target = target
        super().__init__(
            f"Invalid transition: {current.value} → {target.value}"
        )


def validate_transition(current: OperationState, target: OperationState) -> None:
    """
    Raise InvalidTransitionError if the transition is not allowed.
    """
    allowed = VALID_TRANSITIONS.get(current, [])
    if target not in allowed:
        raise InvalidTransitionError(current, target)


def transition(operation: Operation, new_state: OperationState, **kwargs) -> Operation:
    """
    Move *operation* to *new_state*, enforcing the V10 state machine.

    Any extra keyword arguments (e.g. last_evidence, last_error,
    transport_message_id) are set on the operation.

    Returns the mutated operation for convenience.
    """
    validate_transition(operation.state, new_state)
    operation.state = new_state

    import time
    operation.updated_at = time.time()

    for key, value in kwargs.items():
        if hasattr(operation, key):
            setattr(operation, key, value)

    return operation


def is_retryable(operation: Operation) -> bool:
    """Can this operation be retried?"""
    if operation.state != OperationState.FAILED_RETRYABLE:
        return False
    return operation.attempt_count < operation.max_attempts


def needs_reconciliation(operation: Operation) -> bool:
    """Does this operation require reconciliation before any action?"""
    return operation.state in (
        OperationState.UNKNOWN,
        OperationState.RECONCILIATION_REQUIRED,
    )
