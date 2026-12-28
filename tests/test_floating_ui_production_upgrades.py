import json
from pathlib import Path
import queue
import threading
from unittest.mock import MagicMock

import pytest
from PySide6.QtCore import Qt, QPoint, QRect
from PySide6.QtGui import QMouseEvent
from PySide6.QtWidgets import QApplication, QPushButton, QProgressBar, QLabel

from ice.floating_ui import FloatingUI, MainWindow, ResponseCard, StepProgressBar, SignalRelay


@pytest.fixture(scope="session")
def qapp():
    app = QApplication.instance()
    if app is None:
        app = QApplication([])
    return app


def test_step_progress_bar_widget(qapp):
    bar = StepProgressBar()
    assert bar.progress() == 0.0
    assert not bar.isVisible()

    bar.set_progress(0.45)
    assert bar.progress() == pytest.approx(0.45)
    assert bar.isVisible()

    bar.set_progress(1.5)
    assert bar.progress() == 1.0

    bar.set_progress(-0.2)
    assert bar.progress() == 0.0
    assert not bar.isVisible()


def test_step_progress_in_poll_updates_and_relay(qapp):
    cmd_q = queue.Queue()
    relay = SignalRelay()
    win = MainWindow(cmd_q, lambda: {}, None, relay)
    qapp.ui_queue = queue.Queue()

    # Verify visual indicator is between cards and pill
    assert hasattr(win, "step_progress_bar")
    assert win.step_progress_bar is win._step_progress_bar

    # (1) Test via SignalRelay
    relay.step_progress.emit(0.35)
    assert win.step_progress_bar.progress() == pytest.approx(0.35)

    # (2) Test via _poll_updates (fix dropped 'step' event)
    qapp.ui_queue.put({"type": "step", "data": 0.8})
    win._poll_updates()
    assert win.step_progress_bar.progress() == pytest.approx(0.8)

    # (3) Test reset on done / idle
    qapp.ui_queue.put({"type": "done", "data": None})
    win._poll_updates()
    assert win.step_progress_bar.progress() == 0.0


def test_floating_ui_wrapper_step_progress(qapp):
    cmd_q = queue.Queue()
    ui = FloatingUI(cmd_q)
    relay_mock = MagicMock()
    ui._relay = relay_mock

    ui.set_step_progress(3, 6)
    event = ui._update_q.get_nowait()
    assert event["type"] == "step"
    assert event["data"] == pytest.approx(0.5)
    relay_mock.step_progress.emit.assert_called_with(0.5)


def test_persistent_drag_position(qapp, tmp_path, monkeypatch):
    fake_ice_dir = tmp_path / ".ice"
    fake_ice_dir.mkdir(parents=True, exist_ok=True)
    monkeypatch.setattr(Path, "home", lambda: tmp_path)

    cmd_q = queue.Queue()
    relay = SignalRelay()
    win = MainWindow(cmd_q, lambda: {}, None, relay)

    # Simulate position save
    target_pos = QPoint(280, 410)
    win.move(target_pos)
    win._save_position()

    pos_file = fake_ice_dir / "ui_position.json"
    assert pos_file.is_file()
    saved = json.loads(pos_file.read_text(encoding="utf-8"))
    assert saved["x"] == target_pos.x()
    assert saved["y"] == target_pos.y()

    # Move away and restore
    win.move(0, 0)
    win._load_position()
    assert win._custom_pos is not None
    assert win._custom_pos.x() == target_pos.x()
    assert win._custom_pos.y() == target_pos.y()
    assert win.pos().x() == target_pos.x()
    assert win.pos().y() == target_pos.y()


def test_drag_boundary_enforcement(qapp):
    cmd_q = queue.Queue()
    relay = SignalRelay()
    win = MainWindow(cmd_q, lambda: {}, None, relay)
    win.resize(580, 100)

    screen = qapp.primaryScreen()
    geom = screen.availableGeometry() if screen else QRect(0, 0, 1920, 1080)

    # Simulate drag start
    win._drag_pos = QPoint(100, 100)
    win.move(geom.left() + 10, geom.top() + 10)

    # Attempt to drag off screen past top-left: delta = -500, -500
    ev_move_left = QMouseEvent(
        QMouseEvent.Type.MouseMove,
        QPoint(10, 10),
        QPoint(win._drag_pos.x() - 500, win._drag_pos.y() - 500),
        Qt.MouseButton.LeftButton,
        Qt.MouseButton.LeftButton,
        Qt.KeyboardModifier.NoModifier,
    )
    win.mouseMoveEvent(ev_move_left)

    # Window pos must not be less than screen min_x or min_y
    assert win.pos().x() >= geom.left()
    assert win.pos().y() >= geom.top()

    # Attempt to drag off screen past bottom-right: delta = +5000, +5000
    win._drag_pos = QPoint(100, 100)
    ev_move_right = QMouseEvent(
        QMouseEvent.Type.MouseMove,
        QPoint(10, 10),
        QPoint(win._drag_pos.x() + 5000, win._drag_pos.y() + 5000),
        Qt.MouseButton.LeftButton,
        Qt.MouseButton.LeftButton,
        Qt.KeyboardModifier.NoModifier,
    )
    win.mouseMoveEvent(ev_move_right)

    # Window right and bottom must not exceed screen bounds
    assert win.pos().x() + win.width() <= geom.right() + 2
    assert win.pos().y() + win.height() <= geom.bottom() + 2


def test_response_card_copy_button(qapp):
    text_content = "Specialized AI Result output with symbols #123"
    card = ResponseCard(text_content, card_type="response")

    # Verify copy button exists
    assert hasattr(card, "copy_btn")
    assert isinstance(card.copy_btn, QPushButton)
    assert card.copy_btn.toolTip() == "Copy to clipboard"

    # Trigger copy
    ret = card.copy_text()
    assert ret == text_content
    clipboard_text = qapp.clipboard().text()
    assert clipboard_text == text_content

    # Feedback icon shown
    assert card.copy_btn.text() == "✓"


def test_approval_card_visual_timeout_and_decision(qapp):
    cmd_q = queue.Queue()
    relay = SignalRelay()
    win = MainWindow(cmd_q, lambda: {}, None, relay)

    done_event = threading.Event()
    payload = {
        "action": "delete_directory",
        "params": {"path": "/tmp/test"},
        "reason": "Cleanup temp files",
        "timeout": 30,
        "done": done_event,
        "decision": {"value": False},
    }

    win._on_approval_needed(payload)
    assert len(win._cards) > 0
    card = win._cards[-1]

    # Verify visual timeout awareness components
    assert hasattr(card, "timeout_bar")
    assert isinstance(card.timeout_bar, QProgressBar)
    assert hasattr(card, "timeout_lbl")
    assert isinstance(card.timeout_lbl, QLabel)
    assert "30s" in card.timeout_lbl.text()
    assert hasattr(card, "timeout_timer")
    assert card.timeout_timer.isActive()

    # Find the "Allow" button and click it
    allow_btn = None
    for btn in card.findChildren(QPushButton):
        if btn.text() == "Allow":
            allow_btn = btn
            break
    assert allow_btn is not None
    allow_btn.click()

    assert payload["decision"]["value"] is True
    assert done_event.is_set()
    assert not card.timeout_timer.isActive()


def test_approval_card_timeout_auto_deny(qapp):
    cmd_q = queue.Queue()
    relay = SignalRelay()
    win = MainWindow(cmd_q, lambda: {}, None, relay)

    done_event = threading.Event()
    payload = {
        "action": "execute_dangerous_tool",
        "params": {},
        "reason": "Test auto deny",
        "timeout": 0.1,  # Short timeout for testing auto-deny
        "done": done_event,
        "decision": {"value": False},
    }

    win._on_approval_needed(payload)
    card = win._cards[-1]

    # Simulate timer ticks until timeout expires
    for _ in range(3):
        card.timeout_timer.timeout.emit()

    assert payload["decision"]["value"] is False
    assert done_event.is_set()
    assert not card.timeout_timer.isActive()
