import json
from unittest.mock import patch

import pytest

from ice.config import ProductionConfig
from ice.mcp.audit import MCPAuditLog
from ice.recovery import RecoveryWaterfall
from ice.world_model import WorldState


def test_production_config_rejects_invalid_environment():
    with pytest.raises(EnvironmentError):
        ProductionConfig(environment="live").validate()


def test_recovery_has_a_bounded_strategy_budget():
    runner = RecoveryWaterfall(max_strategies=1, max_duration_s=10, settle_time=0)
    with patch.object(runner, "_perform_and_verify", return_value=False):
        result = runner.recover(
            WorldState(),
            {"action": "type", "params": {"text": "hello"}},
            {"action": "type hello", "expect_visual": "hello is visible"},
            "type hello",
        )

    assert result.gave_up is True
    assert result.strategy_used == "budget_exhausted"


def test_mcp_audit_redacts_secrets_and_large_content(tmp_path):
    path = tmp_path / "mcp_audit.jsonl"
    MCPAuditLog(path).record(
        "test",
        token="secret-token",
        body="private body",
        note="x" * 700,
    )

    event = json.loads(path.read_text(encoding="utf-8"))
    assert event["token"] == "[REDACTED]"
    assert event["body"] == "[REDACTED]"
    assert event["note"].endswith("…")
