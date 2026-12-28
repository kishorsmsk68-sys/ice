"""
tests/test_ai_understanding_deepgram.py
=======================================
Tests for:
1. Deepgram live configuration options & modern websocket listener
2. AI Intent & Contact/Message understanding across diverse command forms
3. Clean command & context prompt generation in reason.py
"""

from PIL import Image
from ice.app_skills.whatsapp import get_plan
from ice.reason import decide
from ice.world_model import WorldState
from ice.scene_graph import build_scene_graph


def test_whatsapp_intent_natural_phrasing():
    phrases = [
        ("send message to John on whatsapp saying hello", "john", "hello"),
        ("message Mom on whatsapp saying I will be home soon", "mom", "i will be home soon"),
        ("text Brother on whatsapp that I got the job", "brother", "i got the job"),
        ("whatsapp Alex how are you", "alex", "how are you"),
        ("send a whatsapp message to +919876543210 saying meeting at 5", "+919876543210", "meeting at 5"),
        ("tell Sarah on whatsapp to bring the keys", "sarah", "bring the keys"),
    ]
    for cmd, expected_contact, expected_message in phrases:
        plan = get_plan(cmd)
        assert plan is not None, f"Failed to plan: {cmd}"
        contact = plan[0]["skill_params"].get("contact")
        message = plan[0]["skill_params"].get("message")
        assert contact.lower() == expected_contact.lower(), f"Contact mismatch for '{cmd}': got '{contact}' expected '{expected_contact}'"
        assert message.lower() == expected_message.lower(), f"Message mismatch for '{cmd}': got '{message}' expected '{expected_message}'"


def test_reason_prompt_clean_command_and_scene_enrichment(monkeypatch):
    """Verify that reason.decide cleanly unpacks JSON commands and injects SceneGraph & temporal context."""
    img = Image.new("RGB", (1280, 720), color=(20, 20, 20))
    ws = WorldState()
    ws.current_goal = "Send WhatsApp message to John"
    elements = [
        {"id": 0, "label": "Search Box", "bbox": (50, 50, 200, 30), "type": "text_field"},
        {"id": 1, "label": "Send", "bbox": (1000, 650, 80, 30), "type": "button"},
    ]
    ws.scene_graph = build_scene_graph(elements, "Search", 1280, 720)

    captured_prompt = {}

    def mock_brain_complete(prompt, max_tokens=512, system_override=None):
        captured_prompt["prompt"] = prompt
        return '{"thought": "Click search box", "action": "click", "params": {"element_id": 0}}'

    monkeypatch.setattr("ice.reason.brain_complete", mock_brain_complete)
    monkeypatch.setattr("ice.reason._ollama_circuit.allow", lambda: False)

    # Command passed as serialized step dict (as done by ReasoningAgent)
    raw_step = '{"action": "Click the WhatsApp search box", "expect_ocr": "Search", "world_context": "Huge dump..."}'

    res = decide(
        screenshot=img,
        command=raw_step,
        elements=elements,
        world_state=ws,
    )

    assert res["action"] == "click"
    prompt = captured_prompt.get("prompt", "")

    # Check that raw JSON string was cleaned up
    assert "CURRENT STEP: Click the WhatsApp search box" in prompt
    assert "EXPECTED OUTCOME: Search" in prompt
    assert "OVERALL TASK GOAL: Send WhatsApp message to John" in prompt

    # Check that SceneGraph was injected
    assert "Screen Layout" in prompt
    assert "TOOLBAR" in prompt


# ── Deepgram WebSocket Streaming Lifecycle & Thread Safety Tests ─────────────

import threading
import time
from ice.livekit_voice import DeepgramStreamer, SILENCE_FRAME, KEEPALIVE_INTERVAL_S


class DummyConnection:
    def __init__(self, should_fail: bool = False):
        self.sent: list[bytes] = []
        self.should_fail = should_fail
        self.send_count = 0
        self.finished = False

    def send(self, data: bytes):
        self.send_count += 1
        if self.should_fail:
            raise RuntimeError("Deepgram WebSocket send failure")
        self.sent.append(data)

    def is_connected(self) -> bool:
        return not self.finished and not self.should_fail

    def finish(self):
        self.finished = True


def test_deepgram_audio_loop_lifecycle_and_thread_exit():
    """Verify that _audio_loop exits cleanly when self._connection becomes None."""
    streamer = DeepgramStreamer(api_key="test_key", on_utterance=lambda text: None)
    streamer._running = True

    conn = DummyConnection()
    streamer._connection = conn

    sender = threading.Thread(target=streamer._audio_loop, args=(conn,), daemon=True)
    sender.start()
    assert sender.is_alive()

    # Send audio chunk
    chunk = b"\x01\x02\x03\x04"
    streamer._audio_q.put(chunk)
    time.sleep(0.05)
    assert conn.sent == [chunk]

    # Terminate connection by setting self._connection = None
    streamer._connection = None
    sender.join(timeout=1.0)
    assert not sender.is_alive(), "Audio sender thread leaked after connection cleared!"


def test_deepgram_reconnect_thread_leak_prevention():
    """Verify that multiple reconnects do NOT leak sender threads and old threads terminate."""
    streamer = DeepgramStreamer(api_key="test_key", on_utterance=lambda text: None)
    streamer._running = True

    threads = []
    conns = []

    # Simulate 5 successive reconnect cycles
    for i in range(5):
        conn = DummyConnection()
        conns.append(conn)
        streamer._connection = conn

        sender = threading.Thread(target=streamer._audio_loop, args=(conn,), daemon=True)
        sender.start()
        threads.append(sender)

        # Wait for any previous sender thread to exit
        if len(threads) > 1:
            threads[-2].join(timeout=0.6)
            assert not threads[-2].is_alive(), f"Previous sender thread leaked across reconnect {i}!"

        # Send unique audio chunk to this connection
        chunk = f"chunk_{i}".encode("utf-8")
        streamer._audio_q.put(chunk)
        time.sleep(0.08)
        assert chunk in conn.sent

    # Verify all previous threads have terminated
    for t in threads[:-1]:
        assert not t.is_alive()

    # Clean up final connection
    streamer._connection = None
    threads[-1].join(timeout=0.6)
    assert not threads[-1].is_alive(), "Final sender thread failed to exit!"


def test_deepgram_keepalive_ping_and_error_handling(monkeypatch):
    """Verify keepalive silence frame is sent when idle and exceptions don't loop or spam."""
    streamer = DeepgramStreamer(api_key="test_key", on_utterance=lambda text: None)
    streamer._running = True

    # 1. Test normal keepalive after idle period
    conn_ok = DummyConnection()
    streamer._connection = conn_ok
    monkeypatch.setattr("ice.livekit_voice.KEEPALIVE_INTERVAL_S", 0.05)

    sender_ok = threading.Thread(target=streamer._audio_loop, args=(conn_ok,), daemon=True)
    sender_ok.start()

    # Wait for queue.get timeout (0.2s) + keepalive interval (0.05s)
    time.sleep(0.3)
    assert len(conn_ok.sent) >= 1
    assert conn_ok.sent[0] == SILENCE_FRAME

    # Clean exit
    streamer._connection = None
    sender_ok.join(timeout=0.5)
    assert not sender_ok.is_alive()

    # 2. Test keepalive error handling: exception causes immediate break without spamming
    conn_fail = DummyConnection(should_fail=True)
    streamer._connection = conn_fail

    sender_fail = threading.Thread(target=streamer._audio_loop, args=(conn_fail,), daemon=True)
    sender_fail.start()

    # Let keepalive trigger and fail
    time.sleep(0.3)
    sender_fail.join(timeout=0.5)
    assert not sender_fail.is_alive(), "Sender thread did not exit on keepalive send error!"
    assert conn_fail.send_count == 1, f"Expected 1 failed attempt without spamming, got {conn_fail.send_count}"


def test_deepgram_acoustic_echo_mute_gate(monkeypatch):
    """Verify mic audio is substituted with SILENCE_FRAME when ICE TTS is active."""
    streamer = DeepgramStreamer(api_key="test_key", on_utterance=lambda text: None)
    streamer._running = True

    conn = DummyConnection()
    streamer._connection = conn

    sender = threading.Thread(target=streamer._audio_loop, args=(conn,), daemon=True)
    sender.start()

    # Simulate speaking: mic muted -> silence frame sent
    monkeypatch.setattr("ice.livekit_voice._is_speaking", lambda: True)
    streamer._audio_q.put(b"user_talking_over_tts")
    time.sleep(0.05)
    assert conn.sent[0] == SILENCE_FRAME

    # Simulate quiet: normal audio sent
    monkeypatch.setattr("ice.livekit_voice._is_speaking", lambda: False)
    streamer._audio_q.put(b"clean_user_speech")
    time.sleep(0.05)
    assert conn.sent[1] == b"clean_user_speech"

    streamer._connection = None
    sender.join(timeout=0.5)
    assert not sender.is_alive()

