"""
ice/tts_guard.py
────────────────
Global TTS speaking guard — prevents the AI from hearing its own voice.

When ICE is speaking (TTS playback), the microphone input is suppressed
so Deepgram / Whisper / OpenWakeWord don't transcribe the AI's own output.

Usage:
    from ice.tts_guard import set_speaking, is_speaking
    set_speaking(True)
    ... play audio ...
    set_speaking(False)
"""

from __future__ import annotations

import threading
import time
from typing import Any

_lock = threading.Lock()
_speaking = False
_speaking_until = 0.0  # extra tail silence after TTS ends
_active_count = 0

# Extra seconds to keep mic suppressed after TTS finishes
# (prevents last echo syllable from being picked up)
_TAIL_SILENCE_S = 0.6


def set_speaking(active: bool, force: bool = False) -> None:
    """Called by speak.py before and after any TTS playback.

    Thread-safe and reference-counted so overlapping/queued speech
    holds speaking state True continuously until all speech finishes.
    """
    global _speaking, _speaking_until, _active_count
    with _lock:
        if force:
            _active_count = 0
            _speaking = False
            _speaking_until = 0.0
            return

        if active:
            _active_count += 1
            _speaking = True
            _speaking_until = 0.0  # reset tail timer while speaking
        else:
            _active_count = max(0, _active_count - 1)
            if _active_count == 0:
                _speaking = False
                _speaking_until = time.monotonic() + _TAIL_SILENCE_S


def reset_speaking() -> None:
    """Immediately reset speaking state and clear tail silence (e.g. on interrupt)."""
    set_speaking(False, force=True)


def is_speaking() -> bool:
    """Returns True if TTS is playing or tail-silence buffer is active."""
    with _lock:
        if _speaking or _active_count > 0:
            return True
        if time.monotonic() < _speaking_until:
            return True
    return False


def get_speaking_state() -> dict[str, Any]:
    """Inspect internal guard status for diagnostics and testing."""
    with _lock:
        now = time.monotonic()
        return {
            "speaking": _speaking,
            "active_count": _active_count,
            "tail_active": now < _speaking_until,
            "tail_remaining_s": max(0.0, _speaking_until - now),
        }
