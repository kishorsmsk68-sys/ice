"""Tests for Task 7: _transcribe timing log and single FIFO worker thread."""

from __future__ import annotations

import threading
import time
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np

from ice.voice_pipeline import SAMPLE_RATE, VoicePipeline


def _make_pipeline() -> VoicePipeline:
    with patch("ice.voice_pipeline.SileroVAD"), \
         patch("ice.voice_pipeline.WakeWordDetector"), \
         patch.object(VoicePipeline, "_detect_input_device"):
        p = VoicePipeline(require_wake_word=False)
    p._wake.word = "jarvis"
    return p


def test_transcribe_logs_duration_without_changing_whisper_settings():
    p = _make_pipeline()
    captured_kwargs = {}

    class FakeWhisper:
        def transcribe(self, audio, **kwargs):
            captured_kwargs.update(kwargs)
            time.sleep(0.02)
            return [SimpleNamespace(text="hello world")], None

    p._whisper = FakeWhisper()
    audio = np.zeros(SAMPLE_RATE // 2, dtype=np.float32)

    with patch("ice.voice_pipeline.logger.info") as mock_info:
        out = p._transcribe(audio)

    assert out == "hello world"
    assert captured_kwargs["beam_size"] == 3
    assert captured_kwargs["best_of"] == 3
    assert any("_transcribe took" in str(call.args[0]) and "ms" in str(call.args[0]) for call in mock_info.call_args_list)


def test_transcription_worker_is_single_thread_non_blocking_and_preserves_order():
    p = _make_pipeline()
    results: list[str] = []
    worker_threads: set[int] = set()
    all_done = threading.Event()

    def fake_transcribe(audio: np.ndarray) -> str:
        worker_threads.add(threading.get_ident())
        tag = int(audio[0])
        # First utterance takes longer than second; FIFO single worker must still emit [1, 2, 3].
        time.sleep(0.08 if tag == 1 else 0.01)
        return f"utterance {tag}"

    def on_utt(text: str) -> None:
        results.append(text)
        if len(results) == 3:
            all_done.set()

    p._transcribe = fake_transcribe
    p.on_utterance = on_utt

    t0 = time.monotonic()
    for i in (1, 2, 3):
        p._enqueue_transcription("utterance", np.full(1600, float(i), dtype=np.float32))
    enqueue_ms = (time.monotonic() - t0) * 1000.0

    # Enqueue must return immediately without blocking on transcription
    assert enqueue_ms < 50.0
    assert all_done.wait(timeout=2.0)
    assert results == ["utterance 1", "utterance 2", "utterance 3"]
    assert len(worker_threads) == 1
    assert threading.get_ident() not in worker_threads
    p.stop()
