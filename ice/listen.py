"""
ice/listen.py
─────────────
Speech-to-Text adapter — wraps VoicePipeline for backward compatibility.

The actual audio pipeline lives in voice_pipeline.py.
This module keeps the original Listener / get_listener() public API
so all existing callers continue to work without changes.
"""

from __future__ import annotations

import threading
from typing import Callable, Optional

from loguru import logger

from ice.voice_pipeline import VoicePipeline, get_pipeline


class Listener:
    """
    Backward-compatible STT wrapper over VoicePipeline.
    Callers using Listener().listen() continue to work unchanged.
    """

    def __init__(self) -> None:
        self._pipeline: Optional[VoicePipeline] = None
        self._token_cb: Optional[Callable[[str], None]] = None
        logger.info("[Listener] Initialising advanced voice pipeline…")
        from ice.config import cfg
        self._pipeline = VoicePipeline(
            require_wake_word=cfg.voice.require_wake_word,
            on_token=self._relay_token,
        )
        logger.success("[Listener] Voice pipeline ready.")

    def _relay_token(self, token: str) -> None:
        if self._token_cb:
            try:
                self._token_cb(token)
            except Exception:
                pass

    def set_token_callback(self, cb: Callable[[str], None]) -> None:
        """Wire a callback that receives live transcript tokens as they arrive."""
        self._token_cb = cb

    def listen(
        self,
        timeout: Optional[float] = None,
        abort_check: Optional[Callable[[], bool]] = None,
    ) -> str:
        """
        Block until a complete spoken utterance is detected and transcribed.

        Args:
            timeout:     Max seconds to wait. None = use default (15 s).
            abort_check: Optional callable; if it returns True, listening aborts.

        Returns:
            Transcribed text string (stripped, lowercase).

        Raises:
            TimeoutError: if no speech detected within the timeout window.
        """
        if self._pipeline is None:
            raise RuntimeError("VoicePipeline not initialised.")

        effective_timeout = timeout or 15.0

        import time
        result: list[str] = []
        done = threading.Event()

        old_cb = self._pipeline.on_utterance

        def _capture(text: str) -> None:
            result.append(text)
            done.set()

        self._pipeline.on_utterance = _capture

        # Ensure pipeline is running (idempotent)
        if not self._pipeline._running:
            self._pipeline.start()

        try:
            deadline = time.monotonic() + effective_timeout
            while not done.is_set():
                if abort_check and abort_check():
                    raise TimeoutError("Listening aborted by check.")
                if time.monotonic() > deadline:
                    raise TimeoutError("No speech detected within timeout window.")
                time.sleep(0.05)
            return result[0] if result else ""
        finally:
            self._pipeline.on_utterance = old_cb


# ── Convenience singleton ─────────────────────────────────────────────────────

_listener: Optional[Listener] = None


def get_listener() -> Listener:
    """Return (and lazily create) the module-level Listener singleton."""
    global _listener
    if _listener is None:
        _listener = Listener()
    return _listener

def trigger_manual_wake() -> None:
    """Force the listener to bypass the wake word for one utterance."""
    if _listener and _listener._pipeline:
        _listener._pipeline.trigger_wake()

