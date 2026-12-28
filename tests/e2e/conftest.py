"""
D:\\ice\\tests\\e2e\\conftest.py
────────────────────────────────
Mock harness primitives and shared fixtures for ICE AI E2E test suite.

Hermetic guarantees:
- Zero real OS mouse/keyboard actions (PyAutoGUI intercepted via recorder)
- Zero external network requests (mock WhatsApp transports, synthetic LLM responses)
- Zero audio hardware dependency (silenced speech synthesis, reset TTS guard)
- Zero filesystem state bleed (isolated home directory and failure store SQLite in tmp_path)
- Zero PyAutoGUI failsafe crashes (FAILSAFE=False during test execution)
"""

from __future__ import annotations

import os
import sys
import tempfile
import builtins
import threading
import time
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional
from unittest.mock import MagicMock, patch

# Defensive harness fallback for modules missing top-level standard library imports
builtins.threading = threading
builtins.time = time

import pytest
from PIL import Image

# ---------------------------------------------------------------------------
# 1. Autouse Environment Reset Fixture
# ---------------------------------------------------------------------------

@pytest.fixture(autouse=True)
def clean_ice_env(monkeypatch, tmp_path):
    """
    Hermetic test boundary:
    1. PyAutoGUI safety & instant timing
    2. Clears safety approval state
    3. Resets TTS speaking state
    4. Isolates user home ~/.ice into tmp_path
    5. Isolates failure_store SQLite path
    6. Silences speech serializer output
    """
    import pyautogui
    import ice.safety as safety
    import ice.tts_guard as tts_guard
    import ice.kernel.failure_store as failure_store

    # 1. Disable PyAutoGUI failsafe and pause to prevent edge-of-screen halts
    pyautogui.FAILSAFE = False
    pyautogui.PAUSE = 0.0

    # 2. Reset safety approvals set
    if hasattr(safety, "_approved_actions"):
        safety._approved_actions.clear()
    safety.clear_approval_handler()

    # 3. Reset TTS guard state
    tts_guard.reset_speaking()

    # 4. Isolate user home ~/.ice directory
    ice_home = tmp_path / ".ice"
    ice_home.mkdir(parents=True, exist_ok=True)
    (ice_home / "cache").mkdir(parents=True, exist_ok=True)
    monkeypatch.setattr(Path, "home", lambda: tmp_path)

    # 5. Isolate failure store DB path
    isolated_db = ice_home / "failures.db"
    monkeypatch.setattr(failure_store, "DB_PATH", isolated_db)

    # 6. Silence speech synthesis functions
    monkeypatch.setattr("ice.speak.say", lambda *a, **k: None)
    monkeypatch.setattr("ice.speak.say_async", lambda *a, **k: None)

    yield


# ---------------------------------------------------------------------------
# 2. PyAutoGUI Action Recorder Mock
# ---------------------------------------------------------------------------

class PyAutoGUIRecorder:
    """In-memory recorder for OS input actions with clipboard simulation."""

    def __init__(self, screen_width: int = 1920, screen_height: int = 1080):
        self.events: List[Dict[str, Any]] = []
        self.screen_size = (screen_width, screen_height)
        self._clipboard: str = ""
        self.current_pos = [screen_width // 2, screen_height // 2]

    def size(self):
        return self.screen_size

    def position(self):
        return tuple(self.current_pos)

    def moveTo(self, x, y, *a, **kw):
        self.current_pos = [x, y]
        self.events.append({"action": "moveTo", "x": x, "y": y, "kw": kw})

    def click(self, x=None, y=None, button="left", *a, **kw):
        if x is not None and y is not None:
            self.current_pos = [x, y]
        self.events.append({"action": "click", "x": self.current_pos[0], "y": self.current_pos[1], "button": button})

    def doubleClick(self, x=None, y=None, *a, **kw):
        if x is not None and y is not None:
            self.current_pos = [x, y]
        self.events.append({"action": "doubleClick", "x": self.current_pos[0], "y": self.current_pos[1]})

    def rightClick(self, x=None, y=None, *a, **kw):
        if x is not None and y is not None:
            self.current_pos = [x, y]
        self.events.append({"action": "rightClick", "x": self.current_pos[0], "y": self.current_pos[1]})

    def mouseDown(self, x=None, y=None, button="left", *a, **kw):
        if x is not None and y is not None:
            self.current_pos = [x, y]
        self.events.append({"action": "mouseDown", "x": self.current_pos[0], "y": self.current_pos[1], "button": button})

    def mouseUp(self, x=None, y=None, button="left", *a, **kw):
        if x is not None and y is not None:
            self.current_pos = [x, y]
        self.events.append({"action": "mouseUp", "x": self.current_pos[0], "y": self.current_pos[1], "button": button})

    def dragTo(self, x, y, duration=0.0, button="left", *a, **kw):
        self.current_pos = [x, y]
        self.events.append({"action": "dragTo", "x": x, "y": y, "button": button, "duration": duration})

    def press(self, key, *a, **kw):
        self.events.append({"action": "press", "key": key})

    def hotkey(self, *keys, **kw):
        self.events.append({"action": "hotkey", "keys": list(keys)})

    def write(self, text, *a, **kw):
        self.events.append({"action": "write", "text": text})

    def typewrite(self, text, *a, **kw):
        self.events.append({"action": "typewrite", "text": text})

    def scroll(self, clicks, *a, **kw):
        self.events.append({"action": "scroll", "clicks": clicks})

    def copy(self, text: str):
        self._clipboard = str(text)

    def paste(self) -> str:
        return self._clipboard


@pytest.fixture
def mock_pyautogui(monkeypatch):
    """Fixture replacing real PyAutoGUI and pyperclip with recorded in-memory operations."""
    import pyautogui
    import pyperclip
    import ice.act as act_mod

    recorder = PyAutoGUIRecorder()
    attrs = [
        "size", "position", "moveTo", "click", "doubleClick", "rightClick",
        "mouseDown", "mouseUp", "dragTo", "press", "hotkey", "write", "typewrite", "scroll"
    ]
    for attr in attrs:
        monkeypatch.setattr(pyautogui, attr, getattr(recorder, attr))

    # Also update screen dimensions in act module
    monkeypatch.setattr(act_mod, "_SW", recorder.screen_size[0])
    monkeypatch.setattr(act_mod, "_SH", recorder.screen_size[1])

    monkeypatch.setattr(pyperclip, "copy", recorder.copy)
    monkeypatch.setattr(pyperclip, "paste", recorder.paste)

    return recorder


# ---------------------------------------------------------------------------
# 3. Deterministic Synthetic Screen Capture Mock
# ---------------------------------------------------------------------------

@pytest.fixture
def mock_screen_capture(monkeypatch):
    """Fixture mocking screen capture to return deterministic PIL RGB images."""
    def fake_grab(bbox: Optional[tuple] = None) -> Image.Image:
        width = 1920 if not bbox else (bbox[2] - bbox[0])
        height = 1080 if not bbox else (bbox[3] - bbox[1])
        return Image.new("RGB", (max(1, width), max(1, height)), color=(240, 240, 240))

    try:
        monkeypatch.setattr("ice.capture.grab", fake_grab)
    except Exception:
        pass
    return fake_grab


# ---------------------------------------------------------------------------
# 4. WhatsApp Tri-Tier Controllable Transports
# ---------------------------------------------------------------------------

class MockWhatsAppTransport:
    """Controllable mock implementing WhatsAppTransport interface for testing."""

    def __init__(self, name: str, connected: bool = True, should_fail: bool = False):
        self.name = name
        self.connected = connected
        self.should_fail = should_fail
        self.sent_messages: List[Dict[str, Any]] = []
        self.sent_media_files: List[Dict[str, Any]] = []
        self.opened_chats: List[str] = []

    def is_connected(self) -> bool:
        return self.connected

    def is_available(self) -> bool:
        return self.connected and not self.should_fail

    async def connect(self) -> None:
        if self.should_fail:
            raise RuntimeError(f"Transport '{self.name}' failed to connect")
        self.connected = True

    async def disconnect(self) -> None:
        self.connected = False

    async def send_text(self, jid: str, text: str) -> str:
        if not self.connected or self.should_fail:
            raise RuntimeError(f"Transport '{self.name}' failed to send text")
        msg_id = f"{self.name}-msg-{len(self.sent_messages) + 1}"
        self.sent_messages.append({"jid": jid, "text": text, "id": msg_id})
        return msg_id

    async def send_media(self, jid: str, media_path: str, caption: Optional[str] = None) -> str:
        if not self.connected or self.should_fail:
            raise RuntimeError(f"Transport '{self.name}' failed to send media")
        media_id = f"{self.name}-media-{len(self.sent_media_files) + 1}"
        self.sent_media_files.append({"jid": jid, "media": media_path, "caption": caption, "id": media_id})
        return media_id

    async def send_voice_note(self, jid: str, audio_path: str = "", duration_s: float = 5.0) -> str:
        if not self.connected or self.should_fail:
            raise RuntimeError(f"Transport '{self.name}' failed to send voice note")
        vn_id = f"{self.name}-vn-{len(self.sent_messages) + 1}"
        self.sent_messages.append({"jid": jid, "audio_path": audio_path, "duration_s": duration_s, "id": vn_id})
        return vn_id

    async def open_chat(self, target: str) -> bool:
        if not self.connected or self.should_fail:
            return False
        self.opened_chats.append(target)
        return True

    async def react(self, message_id: str, reaction: str) -> bool:
        return self.connected and not self.should_fail

    async def get_contact(self, jid: str) -> Dict[str, Any]:
        return {"jid": jid, "name": jid.split("@")[0]}

    async def get_chat(self, chat_id: str) -> Dict[str, Any]:
        return {"chat_id": chat_id, "unread": 0}

    async def get_message(self, message_id: str) -> Dict[str, Any]:
        return {"message_id": message_id, "status": "delivered"}

    async def search_messages(self, query: str, filters: Optional[Dict[str, Any]] = None) -> List[Dict[str, Any]]:
        return [{"message_id": "m1", "text": f"Found result for {query}"}]

    async def capabilities(self) -> Dict[str, Any]:
        return {"send_text": True, "send_media": True, "name": self.name}

    async def health(self) -> str:
        return "ok" if (self.connected and not self.should_fail) else "offline"


@pytest.fixture
def mock_whatsapp_transports():
    """Returns a dict of mock transports for baileys, browser, and desktop."""
    return {
        "baileys": MockWhatsAppTransport("baileys", connected=True),
        "browser": MockWhatsAppTransport("browser", connected=True),
        "desktop": MockWhatsAppTransport("desktop", connected=True),
    }


# ---------------------------------------------------------------------------
# 5. Synthetic Trajectory Trace Generator Fixture
# ---------------------------------------------------------------------------

@pytest.fixture
def make_trajectory_trace():
    """Factory fixture generating valid TrajectoryTrace objects for training and lab pipelines."""
    from ice.lab.schema import TrajectoryTrace, TrajectoryMetrics, Action, ActionResult

    def _factory(
        task_id: str = "task_e2e_1",
        success: bool = True,
        verified: bool = True,
        step_count: int = 3,
        failure_code: Optional[str] = None,
        experiment_id: str = "e2e-exp",
    ) -> TrajectoryTrace:
        trace = TrajectoryTrace(
            experiment_id=experiment_id,
            trial_id=f"trial-{task_id}",
            task_id=task_id,
            candidate_id="e2e-candidate-v1",
            model_version="ice-v1",
            environment_id="e2e-win-env",
            result={
                "success": success,
                "verified": verified,
                "failure_code": failure_code,
            },
            metrics=TrajectoryMetrics(
                elapsed_ms=1250,
                total_actions=step_count,
            ),
        )
        actions = []
        tool_calls = []
        for i in range(1, step_count + 1):
            action = Action(
                step=i,
                action_type="click" if i % 2 == 1 else "type",
                parameters={"x": 100 * i, "y": 150 * i} if i % 2 == 1 else {"text": f"Input step {i}"},
            )
            actions.append(action)
            tool_calls.append(ActionResult(
                status="success" if (success or i < step_count) else "error",
                message=f"Output for step {i}",
            ))

        trace.actions = actions
        trace.tool_calls = tool_calls
        return trace

    return _factory


# ---------------------------------------------------------------------------
# 6. Synthetic DatasetExample Generator Fixture
# ---------------------------------------------------------------------------

@pytest.fixture
def make_dataset_example():
    """Factory fixture generating DatasetExample objects for formatter and export pipelines."""
    from datetime import datetime, timezone
    from ice.lab.data.replay_buffer import DatasetExample

    def _factory(
        example_id: str = "ex-e2e-1",
        trajectory_id: str = "traj-e2e-1",
        task_id: str = "task_e2e_1",
        partition: str = "train",
        quality_score: float = 0.95,
        success: bool = True,
        action_types: Optional[List[str]] = None,
        failure_code: Optional[str] = None,
    ) -> DatasetExample:
        return DatasetExample(
            example_id=example_id,
            trajectory_id=trajectory_id,
            task_id=task_id,
            candidate_id="cand-v1",
            experiment_id="exp-v1",
            partition=partition,
            stored_at=datetime.now(timezone.utc).isoformat(),
            quality_score=quality_score,
            success=success,
            action_types=action_types or ["click", "type", "hotkey"],
            failure_code=failure_code,
            lineage={},
        )

    return _factory


# ---------------------------------------------------------------------------
# 7. Programmable Safety Approval Handler Fixture
# ---------------------------------------------------------------------------

@pytest.fixture
def mock_safety_approval():
    """Fixture providing a mock approval handler with call history."""
    calls: List[Dict[str, Any]] = []
    approval_decision = {"allow": True}

    def _handler(action: str, params: dict, reason: str) -> bool:
        calls.append({"action": action, "params": params, "reason": reason})
        return approval_decision["allow"]

    return {
        "handler": _handler,
        "calls": calls,
        "decision": approval_decision,
    }
