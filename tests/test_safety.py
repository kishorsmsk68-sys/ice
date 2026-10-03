import pytest
from unittest.mock import patch
from ice.safety import check_action_safety

def test_safe_action():
    assert check_action_safety("click", {"x": 100, "y": 100}, "Play") == True

def test_inherently_risky_action():
    with patch("builtins.input", return_value="n"):
        assert check_action_safety("run_python", {"script": "os.remove()"}) == False

def test_risky_keyword_in_type():
    with patch("builtins.input", return_value="y"): # User approves
        assert check_action_safety("type", {"text": "delete the database"}) == True

def test_risky_context_text():
    with patch("builtins.input", return_value="n"):
        assert check_action_safety("click", {"element_id": "1"}, "Confirm Transfer") == False

def test_risky_button_text_is_blocked_even_without_ocr_context():
    with patch("ice.safety.say"), patch("builtins.input", return_value="n"):
        assert check_action_safety("click_by_text", {"text": "Delete permanently"}) == False

def test_ui_approval_handler_can_approve_a_risky_action():
    with patch("ice.safety.say"):
        assert check_action_safety(
            "click",
            {"x": 10, "y": 10},
            "Pay now",
            approval_handler=lambda action, params, reason: reason != "",
        ) is True


def test_search_typing_is_not_blocked_by_later_send_goal():
    with patch("ice.safety.say"), patch("builtins.input") as prompt:
        assert check_action_safety(
            "type",
            {"text": "S Kishor"},
            "CURRENT STEP: Type S Kishor in search bar | GOAL: search contact and send hi",
        ) is True
        prompt.assert_not_called()


def test_message_input_enter_requires_approval():
    with patch("ice.safety.say"), patch("builtins.input", return_value="n"):
        assert check_action_safety(
            "type",
            {"text": "hi", "enter": True},
            "CURRENT STEP: Type hi in message input field",
        ) is False


def test_message_batch_requires_approval():
    with patch("ice.safety.say"), patch("builtins.input", return_value="n"):
        assert check_action_safety(
            "batch",
            {
                "actions": [
                    {"action": "click", "params": {"element_id": 4}},
                    {"action": "type", "params": {"text": "hi"}},
                    {"action": "hotkey", "params": {"keys": ["enter"]}},
                ]
            },
            "CURRENT STEP: Use the message input field to send hi",
        ) is False
