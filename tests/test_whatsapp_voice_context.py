"""
tests/test_whatsapp_voice_context.py
─────────────────────────────────────
Comprehensive unit tests for:
1. Act executor WhatsApp handlers: whatsapp_open_chat & whatsapp_search_messages.
2. App skill WhatsApp voice contact & message extraction.
3. Agent contextual clarification resolution for affirmative notification answers.
"""

from unittest.mock import MagicMock, patch
import pytest

from ice.act import execute
from ice.app_skills.whatsapp import get_plan, action_for_step
from ice.agent import Agent


# ── 1. Act Handler Tests ───────────────────────────────────────────────────────

def test_act_handler_map_has_whatsapp_open_chat_and_search():
    from ice import act

    # Intercept execute calls
    with patch("ice.act._whatsapp_open_chat") as mock_open:
        mock_open.return_value = True
        res = execute({"action": "whatsapp_open_chat", "params": {"contact": "John"}})
        assert res is True
        mock_open.assert_called_once_with({"contact": "John"})

    with patch("ice.act._whatsapp_search_messages") as mock_search:
        mock_search.return_value = True
        res = execute({"action": "whatsapp_search_messages", "params": {"query": "groceries"}})
        assert res is True
        mock_search.assert_called_once_with({"query": "groceries"})


def test_whatsapp_open_chat_dispatches_to_kernel():
    from ice.act import _whatsapp_open_chat

    mock_kernel = MagicMock()
    mock_kernel.execute_sync.return_value = MagicMock(success=True)

    with patch("ice.skills.whatsapp.kernel.get_whatsapp_kernel", return_value=mock_kernel), \
         patch("ice.act.say") as mock_say:
        res = _whatsapp_open_chat({"contact": "Mom"})
        assert res is True
        mock_kernel.execute_sync.assert_called_once_with("OPEN_CHAT", target="Mom", source="act")
        mock_say.assert_called_once()
        assert "Mom" in mock_say.call_args[0][0]


def test_whatsapp_open_chat_missing_contact():
    from ice.act import _whatsapp_open_chat

    with patch("ice.act.say") as mock_say:
        res = _whatsapp_open_chat({})
        assert res is False
        mock_say.assert_called_once()
        assert "contact was missing" in mock_say.call_args[0][0].lower()


def test_whatsapp_search_messages_dispatches_to_kernel():
    from ice.act import _whatsapp_search_messages

    mock_kernel = MagicMock()
    mock_kernel.execute_sync.return_value = MagicMock(success=True)

    with patch("ice.skills.whatsapp.kernel.get_whatsapp_kernel", return_value=mock_kernel), \
         patch("ice.act.say") as mock_say:
        res = _whatsapp_search_messages({"query": "meeting tomorrow"})
        assert res is True
        mock_kernel.execute_sync.assert_called_once_with(
            "SEARCH_MESSAGES", target="meeting tomorrow", message="meeting tomorrow", source="act"
        )
        mock_say.assert_called_once()
        assert "meeting tomorrow" in mock_say.call_args[0][0]


def test_whatsapp_search_messages_missing_query():
    from ice.act import _whatsapp_search_messages

    with patch("ice.act.say") as mock_say:
        res = _whatsapp_search_messages({})
        assert res is False
        mock_say.assert_called_once()
        assert "search query was missing" in mock_say.call_args[0][0].lower()


# ── 2. WhatsApp Voice Extraction Tests ─────────────────────────────────────────

def test_voice_send_whatsapp_to_john_hello():
    plan = get_plan("send whatsapp to John hello")
    assert plan is not None
    assert plan[0]["skill_operation"] == "whatsapp_send_message"
    assert plan[0]["skill_params"]["contact"].lower() == "john"
    assert plan[0]["skill_params"]["message"] == "hello"


def test_voice_whatsapp_to_brother_hi():
    plan = get_plan("whatsapp to brother hi")
    assert plan is not None
    assert plan[0]["skill_operation"] == "whatsapp_send_message"
    assert plan[0]["skill_params"]["contact"].lower() == "brother"
    assert plan[0]["skill_params"]["message"] == "hi"


def test_voice_message_mom_on_whatsapp():
    # User said "message mom on whatsapp" with NO message body -> maps to open chat
    plan = get_plan("message mom on whatsapp")
    assert plan is not None
    assert plan[0]["skill_operation"] == "whatsapp_open_chat"
    assert plan[0]["skill_params"]["contact"].lower() == "mom"


def test_voice_message_mom_on_whatsapp_hello():
    # User said "message mom on whatsapp hello" -> sends message
    plan = get_plan("message mom on whatsapp hello")
    assert plan is not None
    assert plan[0]["skill_operation"] == "whatsapp_send_message"
    assert plan[0]["skill_params"]["contact"].lower() == "mom"
    assert plan[0]["skill_params"]["message"] == "hello"


def test_voice_whatsapp_brother_no_message():
    plan = get_plan("whatsapp brother")
    assert plan is not None
    assert plan[0]["skill_operation"] == "whatsapp_open_chat"
    assert plan[0]["skill_params"]["contact"].lower() == "brother"


def test_voice_whatsapp_to_brother_no_message():
    plan = get_plan("whatsapp to brother")
    assert plan is not None
    assert plan[0]["skill_operation"] == "whatsapp_open_chat"
    assert plan[0]["skill_params"]["contact"].lower() == "brother"


def test_voice_open_whatsapp_chat_with_brother():
    plan = get_plan("open whatsapp chat with brother")
    assert plan is not None
    assert plan[0]["skill_operation"] == "whatsapp_open_chat"
    assert plan[0]["skill_params"]["contact"].lower() == "brother"


def test_voice_search_messages_on_whatsapp():
    plan = get_plan("search for groceries on whatsapp")
    assert plan is not None
    assert plan[0]["skill_operation"] == "whatsapp_search_messages"
    assert plan[0]["skill_params"]["query"] == "groceries"


def test_voice_send_variations():
    cases = [
        ("send John a whatsapp message hello", "john", "hello"),
        ("send brother a whatsapp saying hi", "brother", "hi"),
        ("send John a message on whatsapp saying hi", "john", "hi"),
        ("whatsapp message to dad I am on my way", "dad", "i am on my way"),
        ("send to John on whatsapp hello", "john", "hello"),
        ("tell Sarah on whatsapp to bring the keys", "sarah", "bring the keys"),
        ("text Brother on whatsapp that I got the job", "brother", "i got the job"),
    ]
    for cmd, exp_c, exp_m in cases:
        p = get_plan(cmd)
        assert p is not None, f"Failed to parse plan for: {cmd}"
        assert p[0]["skill_operation"] == "whatsapp_send_message"
        assert p[0]["skill_params"]["contact"].lower() == exp_c
        assert p[0]["skill_params"]["message"].lower() == exp_m


def test_ambiguous_open_whatsapp_returns_none():
    # Must return None so native app launch handles it
    assert get_plan("open WhatsApp") is None
    assert get_plan("open whatsapp desktop") is None


def test_action_for_step_mapping():
    step_chat = {"skill": "whatsapp", "skill_operation": "whatsapp_open_chat", "skill_params": {"contact": "Dad"}}
    act_chat = action_for_step(step_chat)
    assert act_chat is not None
    assert act_chat.action == "whatsapp_open_chat"
    assert act_chat.params == {"contact": "Dad"}

    step_search = {"skill": "whatsapp", "skill_operation": "whatsapp_search_messages", "skill_params": {"query": "dinner"}}
    act_search = action_for_step(step_search)
    assert act_search is not None
    assert act_search.action == "whatsapp_search_messages"
    assert act_search.params == {"query": "dinner"}


# ── 3. Notification Affirmative Answer Context Resolution Tests ───────────────

def _create_mock_agent():
    agent = Agent.__new__(Agent)
    agent._ui = MagicMock()
    agent._floating_ui = MagicMock()
    agent._pending_clarification = None
    agent._abort = MagicMock()
    agent.CONFIRMATION_QUESTIONS = Agent.CONFIRMATION_QUESTIONS
    return agent


@pytest.mark.parametrize("affirmative_reply", [
    "read the mail",
    "read it",
    "yes",
    "open it",
    "sure",
    "check it",
    "read the email",
    "show me",
    "please do",
])
def test_notification_affirmative_reply_gmail_maps_cleanly(affirmative_reply):
    agent = _create_mock_agent()
    agent._pending_clarification = {
        "original": "handle Gmail message from Pinterest",
        "question": "Sir, you received a new Gmail message from Pinterest. Would you like me to read it?",
    }

    resolved = agent._apply_contextual_clarification(affirmative_reply)

    assert resolved == "read email from Pinterest"
    assert "Additional user context:" not in resolved
    assert agent._pending_clarification is None


def test_notification_affirmative_reply_whatsapp_maps_cleanly():
    agent = _create_mock_agent()
    agent._pending_clarification = {
        "original": "handle WhatsApp message from John",
        "question": "Sir, you received a new WhatsApp message from John. Would you like me to open it?",
    }

    resolved = agent._apply_contextual_clarification("open it")

    assert resolved == "open WhatsApp chat with John"
    assert "Additional user context:" not in resolved
    assert agent._pending_clarification is None


def test_notification_negative_reply_dismisses():
    agent = _create_mock_agent()
    agent._pending_clarification = {
        "original": "handle Gmail message from Pinterest",
        "question": "Sir, you received a new Gmail message from Pinterest. Would you like me to read it?",
    }

    with patch("ice.agent.say") as mock_say:
        resolved = agent._apply_contextual_clarification("ignore")
        assert resolved is None
        assert agent._pending_clarification is None
        mock_say.assert_called_once()
        assert "dismissed" in mock_say.call_args[0][0].lower()


def test_notification_unrelated_command_discards_and_executes_fresh():
    agent = _create_mock_agent()
    agent._pending_clarification = {
        "original": "handle Gmail message from Pinterest",
        "question": "Sir, you received a new Gmail message from Pinterest. Would you like me to read it?",
    }

    resolved = agent._apply_contextual_clarification("Create a 3D coffee cup in Blender")
    assert resolved == "Create a 3D coffee cup in Blender"
    assert agent._pending_clarification is None
