import pytest

whatsapp_uia = pytest.importorskip("ice.whatsapp_uia", reason="ice.whatsapp_uia was replaced by modern baileys/desktop transport")
from ice.whatsapp_uia import _extract_contact, _intent_hint


def test_extract_contact_from_unquoted_task():
    assert _extract_contact(
        "search S Kishor contact and click it to send hi message"
    ) == "S Kishor"


def test_extract_contact_after_click_the():
    assert _extract_contact("Click the S Kishor contact") == "S Kishor"


def test_intent_hint_prioritizes_current_step_over_goal():
    hint = (
        "CURRENT STEP: Click the S Kishor contact | "
        "DECISION: Select the matching contact | "
        "GOAL: search S Kishor contact and send hi"
    )
    assert _intent_hint(hint) == "Click the S Kishor contact | Select the matching contact"


def test_search_typing_does_not_press_enter_before_contact_selection(monkeypatch):
    calls = []
    monkeypatch.setattr(whatsapp_uia, "_find_window", lambda: object())
    monkeypatch.setattr(
        whatsapp_uia,
        "_type_into_focused_control",
        lambda window, text, enter: calls.append((text, enter)) or True,
    )

    result = whatsapp_uia._execute_whatsapp_action(
        {"action": "type", "params": {"text": "Brother", "enter": True}},
        "WhatsApp | CURRENT STEP: Search for Brother contact",
    )

    assert result is True
    assert calls == [("Brother", False)]
