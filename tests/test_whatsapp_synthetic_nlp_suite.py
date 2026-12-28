"""
tests/test_whatsapp_synthetic_nlp_suite.py
──────────────────────────────────────────
Synthetic Natural Language Test Suite for ICE AI WhatsApp Automation Subsystem.
Validates exact intent parsing (build_specialist_plan / get_plan) and mocked end-to-end execution
across 25+ diverse, realistic natural language commands.
"""

from unittest.mock import MagicMock, patch
import pytest

from ice.app_skills.registry import build_specialist_plan, specialist_action
from ice.app_skills.whatsapp import get_plan, action_for_step


# ─────────────────────────────────────────────────────────────────────────────
# 1. PARSING TEST CASES (25+ Diverse Scenarios)
# ─────────────────────────────────────────────────────────────────────────────

NLP_SEND_MESSAGE_CASES = [
    # Category A: Standard & Direct Messaging
    (
        "send message to Alice on WhatsApp saying dinner is at 7",
        "Alice",
        "dinner is at 7",
    ),
    (
        "whatsapp Bob 'can you send the spreadsheet?'",
        "Bob",
        "can you send the spreadsheet?",
    ),
    (
        "text Charlie on WhatsApp: please call me urgently",
        "Charlie",
        "please call me urgently",
    ),
    (
        "tell Mom on WhatsApp that I will be late tonight",
        "Mom",
        "I will be late tonight",
    ),
    (
        "send a whatsapp message to +1 (555) 234-5678 saying hello there",
        "+1 (555) 234-5678",
        "hello there",
    ),

    # Category B: Honorifics & "with text" / "that says"
    (
        "send message to Dr. Smith on WhatsApp with text please review",
        "Dr. Smith",
        "please review",
    ),
    (
        "send whatsapp to Prof. Davis that says class is cancelled",
        "Prof. Davis",
        "class is cancelled",
    ),
    (
        "message Mr. Wayne on whatsapp with text call me",
        "Mr. Wayne",
        "call me",
    ),
    (
        "send a message to Mrs. Hudson on WhatsApp saying tea is ready",
        "Mrs. Hudson",
        "tea is ready",
    ),

    # Category C: Preposition Bleed Prevention
    (
        "send report to Dr. Smith on WhatsApp saying here is the file",
        "Dr. Smith",
        "here is the file",
    ),
    (
        "send the quarterly update to Dr. Smith on WhatsApp saying done",
        "Dr. Smith",
        "done",
    ),
    (
        "send the project status update to Sarah on WhatsApp saying all green",
        "Sarah",
        "all green",
    ),

    # Category D: Message Payload Containing Negative Words (Must Send!)
    (
        "send message to Bob on WhatsApp saying do not forget the keys",
        "Bob",
        "do not forget the keys",
    ),
    (
        "tell Alice on WhatsApp that I cannot make it today",
        "Alice",
        "I cannot make it today",
    ),
]


NLP_MEDIA_ATTACHMENT_CASES = [
    # Category E: File & Document Attachments
    (
        "send file budget.xlsx to Alice on WhatsApp",
        "Alice",
        "budget.xlsx",
        "",
    ),
    (
        "attach document quarterly_review.pdf to Bob on WhatsApp with caption Q3 results",
        "Bob",
        "quarterly_review.pdf",
        "Q3 results",
    ),
    (
        "send image screenshot.png to Dr. Watson on WhatsApp saying look at this error",
        "Dr. Watson",
        "screenshot.png",
        "look at this error",
    ),
    (
        "send document presentation.pptx to Prof. Davis on WhatsApp that says slides for lecture",
        "Prof. Davis",
        "presentation.pptx",
        "slides for lecture",
    ),
    (
        "send archive data_backup.zip to SysAdmin on WhatsApp with text please restore",
        "SysAdmin",
        "data_backup.zip",
        "please restore",
    ),
]


NLP_READ_MESSAGES_CASES = [
    # Category F: Read / Check Unread Messages
    (
        "check WhatsApp messages from David",
        "David",
        False,
    ),
    (
        "read unread messages on WhatsApp",
        "",
        True,
    ),
    (
        "check unread messages from Alice on WhatsApp",
        "Alice",
        True,
    ),
    (
        "read messages from Alice on WhatsApp",
        "Alice",
        False,
    ),
    (
        "check my unread messages on WhatsApp",
        "",
        True,
    ),
]


NLP_NEGATION_REJECTION_CASES = [
    # Category G: Negation Rejection (Must return None / No Action Plan)
    "do not send a whatsapp to Bob",
    "don't message Charlie on WhatsApp",
    "never text Alice on WhatsApp",
    "do not send message to Dr. Smith on WhatsApp saying here is the file",
    "don't send file budget.xlsx to Alice on WhatsApp",
    "please do not send a whatsapp to John",
    "stop sending messages to Eve on WhatsApp",
    "do not open whatsapp chat with Frank",
]


NLP_OTHER_CASES = [
    # Category H: Voice, Open Chat, Search
    (
        "send a voice note to Brother on WhatsApp",
        "whatsapp_send_voice_note",
        {"contact": "brother", "duration_s": 5.0},
    ),
    (
        "open WhatsApp chat with Mom",
        "whatsapp_open_chat",
        {"contact": "Mom"},
    ),
    (
        "search for groceries on WhatsApp",
        "whatsapp_search_messages",
        {"query": "groceries"},
    ),
]


# ─────────────────────────────────────────────────────────────────────────────
# 2. PARSING TESTS
# ─────────────────────────────────────────────────────────────────────────────

@pytest.mark.parametrize("command,expected_contact,expected_message", NLP_SEND_MESSAGE_CASES)
def test_nlp_parsing_send_message(command, expected_contact, expected_message):
    plan = build_specialist_plan(command)
    assert plan is not None, f"Failed to parse plan for command: {command}"
    assert len(plan) == 1
    step = plan[0]
    assert step["skill"] == "whatsapp"
    assert step["skill_operation"] == "whatsapp_send_message"
    assert step["skill_params"]["contact"].lower() == expected_contact.lower()
    assert step["skill_params"]["message"].strip().lower() == expected_message.strip().lower()


@pytest.mark.parametrize("command,expected_contact,expected_media,expected_caption", NLP_MEDIA_ATTACHMENT_CASES)
def test_nlp_parsing_send_media(command, expected_contact, expected_media, expected_caption):
    plan = build_specialist_plan(command)
    assert plan is not None, f"Failed to parse media plan for command: {command}"
    assert len(plan) == 1
    step = plan[0]
    assert step["skill"] == "whatsapp"
    assert step["skill_operation"] == "whatsapp_send_media"
    assert step["skill_params"]["contact"].lower() == expected_contact.lower()
    assert step["skill_params"]["media_path"] == expected_media
    if expected_caption:
        assert step["skill_params"]["caption"].strip().lower() == expected_caption.strip().lower()


@pytest.mark.parametrize("command,expected_contact,expected_unread_only", NLP_READ_MESSAGES_CASES)
def test_nlp_parsing_read_messages(command, expected_contact, expected_unread_only):
    plan = build_specialist_plan(command)
    assert plan is not None, f"Failed to parse read plan for command: {command}"
    assert len(plan) == 1
    step = plan[0]
    assert step["skill"] == "whatsapp"
    assert step["skill_operation"] == "whatsapp_read_messages"
    if expected_contact:
        assert step["skill_params"]["contact"].lower() == expected_contact.lower()
    assert step["skill_params"].get("unread_only") == expected_unread_only


@pytest.mark.parametrize("command", NLP_NEGATION_REJECTION_CASES)
def test_nlp_parsing_negation_rejection(command):
    plan = build_specialist_plan(command)
    assert plan is None, f"Negation command generated a false plan: {command} -> {plan}"


@pytest.mark.parametrize("command,expected_op,expected_params", NLP_OTHER_CASES)
def test_nlp_parsing_other_operations(command, expected_op, expected_params):
    plan = build_specialist_plan(command)
    assert plan is not None, f"Failed to parse plan for command: {command}"
    step = plan[0]
    assert step["skill"] == "whatsapp"
    assert step["skill_operation"] == expected_op
    for k, v in expected_params.items():
        if isinstance(v, str):
            assert step["skill_params"][k].lower() == v.lower()
        else:
            assert step["skill_params"][k] == v


# ─────────────────────────────────────────────────────────────────────────────
# 3. MOCKED EXECUTION TESTS
# ─────────────────────────────────────────────────────────────────────────────

def test_mocked_execution_send_message_flow():
    from ice.act import execute

    cmd = "send report to Dr. Smith on WhatsApp saying here is the file"
    plan = build_specialist_plan(cmd)
    assert plan is not None

    action_obj = specialist_action(plan[0])
    assert action_obj is not None
    assert action_obj.action == "whatsapp_send_message"

    mock_kernel = MagicMock()
    mock_kernel.execute_sync.return_value = MagicMock(success=True)

    with patch("ice.skills.whatsapp.kernel.get_whatsapp_kernel", return_value=mock_kernel), \
         patch("ice.act.say") as mock_say:
        success = execute({"action": action_obj.action, "params": action_obj.params})
        assert success is True
        mock_kernel.execute_sync.assert_called_once_with(
            "SEND_TEXT", target="Dr. Smith", message="here is the file", source="act"
        )
        mock_say.assert_called_once()


def test_mocked_execution_send_media_flow():
    from ice.act import execute

    cmd = "attach document quarterly_review.pdf to Bob on WhatsApp with caption Q3 results"
    plan = build_specialist_plan(cmd)
    assert plan is not None

    action_obj = specialist_action(plan[0])
    assert action_obj is not None
    assert action_obj.action == "whatsapp_send_media"

    mock_kernel = MagicMock()
    mock_kernel.execute_sync.return_value = MagicMock(success=True)

    with patch("ice.skills.whatsapp.kernel.get_whatsapp_kernel", return_value=mock_kernel), \
         patch("ice.act.say"):
        success = execute({"action": action_obj.action, "params": action_obj.params})
        assert success is True
        mock_kernel.execute_sync.assert_called_once_with(
            "SEND_MEDIA", target="Bob", media_path="quarterly_review.pdf", caption="Q3 results", source="act"
        )


def test_mocked_execution_search_messages_flow():
    from ice.act import execute

    cmd = "search for groceries on WhatsApp"
    plan = build_specialist_plan(cmd)
    assert plan is not None

    action_obj = specialist_action(plan[0])
    assert action_obj is not None
    assert action_obj.action == "whatsapp_search_messages"

    mock_kernel = MagicMock()
    mock_kernel.execute_sync.return_value = MagicMock(success=True)

    with patch("ice.skills.whatsapp.kernel.get_whatsapp_kernel", return_value=mock_kernel), \
         patch("ice.act.say"):
        success = execute({"action": action_obj.action, "params": action_obj.params})
        assert success is True
        mock_kernel.execute_sync.assert_called_once_with(
            "SEARCH_MESSAGES", target="groceries", message="groceries", source="act"
        )
