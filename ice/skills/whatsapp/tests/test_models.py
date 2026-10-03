"""
ice/skills/whatsapp/tests/test_models.py
─────────────────────────────────────────
Tests for canonical data models.
"""

from ice.skills.whatsapp.models import (
    generate_idempotency_key,
    OperationState,
    VALID_TRANSITIONS
)

def test_idempotency_key_generation():
    key1 = generate_idempotency_key("op1", "123@s.whatsapp.net", "payloadA")
    key2 = generate_idempotency_key("op1", "123@s.whatsapp.net", "payloadA")
    key3 = generate_idempotency_key("op2", "123@s.whatsapp.net", "payloadA")
    
    assert key1 == key2
    assert key1 != key3

def test_valid_transitions():
    assert OperationState.VALIDATING in VALID_TRANSITIONS[OperationState.CREATED]
    assert OperationState.SENT not in VALID_TRANSITIONS[OperationState.CREATED]
