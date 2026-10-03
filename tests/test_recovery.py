from ice.recovery import RecoveryWaterfall
from ice.world_model import WorldState


def test_recovery_does_not_claim_success_when_verification_fails():
    runner = RecoveryWaterfall(
        action_executor=lambda action: True,
        verification_fn=lambda action, step: False,
        settle_time=0,
    )

    result = runner._retry_same(
        WorldState(),
        {"action": "type", "params": {"text": "hello"}},
        {"action": "type hello", "expect_visual": "hello is visible"},
        "type hello",
    )

    assert result.success is False


def test_recovery_never_retries_a_stale_coordinate_click():
    calls = []
    runner = RecoveryWaterfall(action_executor=lambda action: calls.append(action) or True)

    result = runner._retry_same(
        WorldState(),
        {"action": "click", "params": {"x": 100, "y": 100}},
        {"action": "click the Save button", "expect_visual": "saved"},
        "click the Save button",
    )

    assert result.success is False
    assert calls == []
