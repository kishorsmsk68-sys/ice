"""Regression tests for WhatsApp Desktop state recovery."""

import ice.whatsapp_desktop as desktop


class FakePyAuto:
    def __init__(self):
        self.events = []
        self.PAUSE = 0.0

    def press(self, key):
        self.events.append(("press", key))

    def hotkey(self, *keys):
        self.events.append(("hotkey", keys))

    def typewrite(self, text, interval=0):
        self.events.append(("typewrite", text))

    def click(self, x, y):
        self.events.append(("click", (x, y)))


def test_open_chat_closes_media_viewer_before_contact_search(monkeypatch):
    fake = FakePyAuto()
    monkeypatch.setattr(desktop, "_HAS_GUI", True)
    monkeypatch.setattr(desktop, "pyautogui", fake)
    monkeypatch.setattr(desktop, "_focus_or_open_whatsapp", lambda: True)
    monkeypatch.setattr(desktop, "_screenshot_and_ocr", lambda: "")
    monkeypatch.setattr(desktop.time, "sleep", lambda _: None)

    assert desktop._open_chat("Ada") is True

    # Expect 3 Esc presses to clear transient UI followed by Ctrl+K search hotkey
    assert fake.events[:4] == [
        ("press", "esc"),
        ("press", "esc"),
        ("press", "esc"),
        ("hotkey", ("ctrl", "k")),
    ]
    # Name entered via clipboard paste or typewrite fallback
    assert ("hotkey", ("ctrl", "v")) in fake.events or ("typewrite", "Ada") in fake.events


def test_open_chat_typewrite_fallback_when_clipboard_copy_fails(monkeypatch):
    fake = FakePyAuto()
    monkeypatch.setattr(desktop, "_HAS_GUI", True)
    monkeypatch.setattr(desktop, "pyautogui", fake)
    monkeypatch.setattr(desktop, "_focus_or_open_whatsapp", lambda: True)
    monkeypatch.setattr(desktop, "_screenshot_and_ocr", lambda: "")
    monkeypatch.setattr(desktop, "_safe_clipboard_copy", lambda _: False)
    monkeypatch.setattr(desktop.time, "sleep", lambda _: None)

    assert desktop._open_chat("Ada") is True
    assert ("typewrite", "Ada") in fake.events


def test_open_chat_returns_false_and_clears_search_on_failure(monkeypatch):
    fake = FakePyAuto()
    monkeypatch.setattr(desktop, "_HAS_GUI", True)
    monkeypatch.setattr(desktop, "pyautogui", fake)
    monkeypatch.setattr(desktop, "_focus_or_open_whatsapp", lambda: True)
    monkeypatch.setattr(desktop, "_screenshot_and_ocr", lambda: "no results found for unknownperson")
    monkeypatch.setattr(desktop.time, "sleep", lambda _: None)

    assert desktop._open_chat("UnknownPerson") is False
    # Verifies search box is cleared with Esc
    assert fake.events[-1] == ("press", "esc")


def test_send_message_aborts_safely_when_chat_fails_to_open(monkeypatch):
    fake = FakePyAuto()
    monkeypatch.setattr(desktop, "_HAS_GUI", True)
    monkeypatch.setattr(desktop, "pyautogui", fake)
    monkeypatch.setattr(desktop, "_open_chat", lambda _: False)

    assert desktop.send_message("UnknownPerson", "Confidential text") is False
    # Verifies no message typing or Enter key was sent
    assert fake.events == []
