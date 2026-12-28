import pytest
from unittest.mock import patch
from ice.planner import Planner
from ice.world_model import WorldState

def test_planner_basic_instantiation():
    planner = Planner()
    assert planner is not None

def test_planner_can_parse_valid_json():
    planner = Planner()
    # Planner.plan() expects the LLM to return a JSON array of steps, not a dict
    mock_response = '[{"step": 1, "action": "click", "expect_ocr": "", "expect_visual": "test"}]'
    with patch("ice.reason.brain_complete", return_value=mock_response):
        result = planner.plan("click something", WorldState())
        assert result is not None
        assert len(result) == 1
        first_node = list(result.values())[0] if isinstance(result, dict) else result[0]
        action = getattr(first_node, "action", None) or first_node.get("action")
        assert action == "click"
