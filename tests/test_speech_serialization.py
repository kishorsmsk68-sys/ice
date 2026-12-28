"""
tests/test_speech_serialization.py
==================================
Unit and concurrency tests for:
1. SpeechSerializer thread safety and FIFO execution (preventing parallel audio collisions).
2. Queue deduplication within duplicate detection windows.
3. Interrupt priority and urgent speech preemption.
4. TTS Guard strictness across queued items (no mic echo leak between consecutive items).
"""

import threading
import time
import pytest
from ice.speak import (
    SpeechSerializer,
    SpeechItem,
    say,
    say_async,
    say_async_acknowledgment,
    get_butler_acknowledgment,
    stop_speaking,
    interrupt_speech,
    is_speaking,
)
from ice import tts_guard


def test_tts_guard_reference_counting_and_tail_silence():
    """Verify set_speaking reference counting holds True until last caller finishes."""
    tts_guard.reset_speaking()
    assert not tts_guard.is_speaking()

    # First caller acquires
    tts_guard.set_speaking(True)
    assert tts_guard.is_speaking()
    state = tts_guard.get_speaking_state()
    assert state["active_count"] == 1
    assert state["speaking"] is True

    # Second caller acquires concurrently
    tts_guard.set_speaking(True)
    assert tts_guard.is_speaking()
    assert tts_guard.get_speaking_state()["active_count"] == 2

    # First caller releases — speaking MUST remain True because count > 0!
    tts_guard.set_speaking(False)
    assert tts_guard.is_speaking()
    assert tts_guard.get_speaking_state()["active_count"] == 1
    assert tts_guard.get_speaking_state()["speaking"] is True

    # Second caller releases — now count is 0, tail silence buffer starts
    tts_guard.set_speaking(False)
    state = tts_guard.get_speaking_state()
    assert state["active_count"] == 0
    assert state["speaking"] is False
    assert state["tail_active"] is True
    assert tts_guard.is_speaking() is True  # tail buffer active

    # Force reset immediately clears tail buffer (e.g. on user speech interrupt)
    tts_guard.reset_speaking()
    assert tts_guard.is_speaking() is False
    assert tts_guard.get_speaking_state()["tail_active"] is False


def test_speech_serializer_fifo_serialization(monkeypatch):
    """Verify parallel say / say_async calls execute sequentially without overlapping."""
    tts_guard.reset_speaking()
    serializer = SpeechSerializer()

    execution_log = []
    concurrency_counter = [0]
    max_concurrency = [0]
    lock = threading.Lock()

    def mock_play(text: str):
        with lock:
            concurrency_counter[0] += 1
            if concurrency_counter[0] > max_concurrency[0]:
                max_concurrency[0] = concurrency_counter[0]
            execution_log.append(f"start:{text}")

        # Simulate playback duration
        time.sleep(0.06)

        with lock:
            execution_log.append(f"end:{text}")
            concurrency_counter[0] -= 1

    monkeypatch.setattr(serializer, "_play_speech_direct", mock_play)

    # Launch 4 speech requests concurrently from different threads
    threads = []
    texts = ["Task 1", "Task 2", "Task 3", "Task 4"]

    for t_text in texts:
        t = threading.Thread(target=lambda txt=t_text: serializer.say(txt, dedup=False))
        threads.append(t)

    # Start all threads simultaneously
    for t in threads:
        t.start()
    for t in threads:
        t.join(timeout=5.0)

    # 1. Max concurrency MUST be exactly 1 (no overlapping audio playback!)
    assert max_concurrency[0] == 1, f"Audio played concurrently! max_concurrency={max_concurrency[0]}"

    # 2. Sequential starts and ends must alternate in FIFO order
    assert len(execution_log) == 8
    expected_order = []
    for txt in texts:
        expected_order.extend([f"start:{txt}", f"end:{txt}"])
    assert execution_log == expected_order


def test_speech_guard_held_continuously_across_queued_items(monkeypatch):
    """Verify tts_guard.is_speaking() remains strictly True across consecutive queued items."""
    tts_guard.reset_speaking()
    serializer = SpeechSerializer()

    guard_checks_between_items = []
    lock = threading.Lock()

    def mock_play(text: str):
        time.sleep(0.05)
        with lock:
            # Check if tts_guard is True during playback and queue transition
            guard_checks_between_items.append(tts_guard.is_speaking())

    monkeypatch.setattr(serializer, "_play_speech_direct", mock_play)

    # Enqueue 3 items
    serializer.enqueue("Sentence A", dedup=False)
    serializer.enqueue("Sentence B", dedup=False)
    serializer.enqueue("Sentence C", dedup=False)

    # Immediately after queuing, is_speaking must be True
    assert tts_guard.is_speaking() is True

    # Wait for queue to drain
    while serializer.is_speaking():
        time.sleep(0.02)

    assert len(guard_checks_between_items) == 3
    # Every single check must have been strictly True
    assert all(guard_checks_between_items), f"Guard dropped during playback: {guard_checks_between_items}"

    # Once fully drained, tail silence buffer should be active
    assert tts_guard.get_speaking_state()["tail_active"] is True
    tts_guard.reset_speaking()
    assert not tts_guard.is_speaking()


def test_queue_deduplication(monkeypatch):
    """Verify identical speech requests in queue or within time window are deduplicated."""
    tts_guard.reset_speaking()
    serializer = SpeechSerializer()
    spoken_items = []

    def mock_play(text: str):
        spoken_items.append(text)
        time.sleep(0.04)

    monkeypatch.setattr(serializer, "_play_speech_direct", mock_play)

    # 1. Concurrently enqueue identical messages
    item1 = serializer.enqueue("Opening Google Chrome, sir.", dedup=True)
    item2 = serializer.enqueue("Opening Google Chrome, sir.", dedup=True)
    item3 = serializer.enqueue("opening   google chrome, sir.  ", dedup=True)  # Normalized duplicate

    assert item1 is not None
    assert item2 is None, "Duplicate item2 was not dropped!"
    assert item3 is None, "Duplicate item3 was not dropped!"

    # Wait for item1 to complete
    item1.done_event.wait(timeout=2.0)
    time.sleep(0.05)

    # 2. Immediate repeat of recently spoken text within window is dropped
    item4 = serializer.enqueue("Opening Google Chrome, sir.", dedup=True)
    assert item4 is None, "Immediate repeat was not dropped!"

    # 3. Different message is NOT dropped
    item5 = serializer.enqueue("Chrome is now ready.", dedup=True)
    assert item5 is not None
    item5.done_event.wait(timeout=2.0)

    # 4. Explicit dedup=False allows duplicate
    item6 = serializer.enqueue("Chrome is now ready.", dedup=False)
    assert item6 is not None
    item6.done_event.wait(timeout=2.0)

    assert spoken_items == [
        "Opening Google Chrome, sir.",
        "Chrome is now ready.",
        "Chrome is now ready.",
    ]


def test_interrupt_and_urgent_speech_priority(monkeypatch):
    """Verify urgent speech cancels pending queue and preempts ongoing speech."""
    tts_guard.reset_speaking()
    serializer = SpeechSerializer()

    events = []

    def mock_play(text: str):
        events.append(f"started:{text}")
        for _ in range(20):
            if serializer._interrupt_event.is_set():
                events.append(f"interrupted:{text}")
                return
            time.sleep(0.02)
        events.append(f"finished:{text}")

    monkeypatch.setattr(serializer, "_play_speech_direct", mock_play)

    # Enqueue long task and queued task
    item1 = serializer.enqueue("Long running speech task", dedup=False)
    item2 = serializer.enqueue("Queued background speech task", dedup=False)

    time.sleep(0.04)
    assert "started:Long running speech task" in events

    # Urgent speech arrives!
    urgent_item = serializer.enqueue("URGENT: Emergency stop!", urgent=True)
    assert urgent_item is not None

    urgent_item.done_event.wait(timeout=3.0)

    # Verify item2 was cancelled and never started
    assert item2.cancelled is True
    assert "started:Queued background speech task" not in events

    # Verify urgent speech executed
    assert "started:URGENT: Emergency stop!" in events


def test_butler_acknowledgment_serialization(monkeypatch):
    """Verify say_async_acknowledgment routes cleanly through serializer."""
    tts_guard.reset_speaking()
    spoken = []

    def mock_say(text, urgent=False, interrupt=False, dedup=True, timeout=60.0):
        spoken.append(text)
        return True

    monkeypatch.setattr("ice.speak.speech_serializer.say", mock_say)

    ack = get_butler_acknowledgment("play some jazz on youtube")
    assert "media" in ack.lower() or "right away" in ack.lower()

    t = say_async_acknowledgment("play some jazz on youtube")
    t.join(timeout=2.0)

    assert len(spoken) == 1
    assert spoken[0] == ack


def test_user_speech_interrupt_stops_playback(monkeypatch):
    """Verify calling stop_speaking cancels queue and resets tts_guard immediately."""
    tts_guard.reset_speaking()
    serializer = SpeechSerializer()

    def mock_play(text: str):
        while not serializer._interrupt_event.is_set():
            time.sleep(0.02)

    monkeypatch.setattr(serializer, "_play_speech_direct", mock_play)

    item1 = serializer.enqueue("Speech item 1", dedup=False)
    item2 = serializer.enqueue("Speech item 2", dedup=False)
    time.sleep(0.05)

    assert serializer.is_speaking() is True

    # User starts speaking -> Deepgram / STT triggers interrupt
    serializer.interrupt()

    assert item1.cancelled is True
    assert item2.cancelled is True
    assert serializer.queue_size() == 0
    # Guard must be immediately reset without tail lag
    assert not tts_guard.is_speaking()
