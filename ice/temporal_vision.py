"""
ice/temporal_vision.py
=======================
Multi-Frame Screen State Tracker — ICE's short-term visual memory.

Problem solved
--------------
ICE operates frame-by-frame with no memory of what the screen looked like
500 ms ago.  This means:
  • Clicking a button that shows "Sending..." → ICE immediately declares success
    without knowing whether "Sending..." then changed to "Sent ✓" or "Error".
  • Screen stuck on the same loading spinner for 5 s → ICE keeps retrying.
  • Action had zero visible effect → ICE doesn't know the click missed.

TemporalVision maintains a ring buffer of the last N frames and answers
questions like:
  • did_screen_change_after_action()   → did my click DO anything?
  • is_stuck()                         → am I in a loop?
  • how_long_loading()                 → how long has the spinner been visible?

Usage
-----
    from ice.temporal_vision import get_temporal

    temporal = get_temporal()                    # process-wide singleton
    temporal.push(screenshot, ocr_text, "click")

    if temporal.is_stuck():
        # inject "check if loop" interrupt
        ...

    if not temporal.did_screen_change_after_action():
        # click had no visible effect → re-detect element
        ...

    print(temporal.summarize_for_llm())
"""

from __future__ import annotations

import time
from collections import deque
from dataclasses import dataclass, field
from typing import Optional

import numpy as np
from loguru import logger
from PIL import Image


# ── Frame record ─────────────────────────────────────────────────────────────

@dataclass
class Frame:
    """A single captured screen frame with metadata."""
    screenshot:      Image.Image
    ocr_text:        str   = ""
    timestamp:       float = field(default_factory=time.monotonic)
    diff_from_prev:  float = 0.0   # pixel diff ratio vs previous frame
    event:           str   = ""    # "click", "type", "scroll", "idle", etc.


# ── Core temporal tracker ─────────────────────────────────────────────────────

class TemporalVision:
    """
    Ring buffer of recent frames with automatic change detection.

    Thread-safety: push() is safe to call from any thread.
    The deque and all reads are GIL-protected (no extra lock needed for CPython).
    """

    # Keywords that indicate a loading state in OCR text
    _LOADING_KW = [
        "loading", "please wait", "fetching", "processing",
        "just a moment", "preparing", "syncing",
    ]

    def __init__(self, capacity: int = 10) -> None:
        self._frames: deque[Frame] = deque(maxlen=capacity)

    # ── Ingestion ─────────────────────────────────────────────────────────────

    def push(
        self,
        screenshot: Image.Image,
        ocr_text: str = "",
        event: str = "idle",
    ) -> Frame:
        """
        Add a new frame to the ring buffer.

        Args:
            screenshot: Current PIL screenshot.
            ocr_text:   OCR text from the current frame (optional).
            event:      What ICE just did ('click', 'type', 'scroll', 'idle').

        Returns:
            The newly created Frame.
        """
        diff = 0.0
        if self._frames:
            diff = _pixel_diff(self._frames[-1].screenshot, screenshot)

        frame = Frame(
            screenshot=screenshot,
            ocr_text=ocr_text,
            timestamp=time.monotonic(),
            diff_from_prev=diff,
            event=event,
        )
        self._frames.append(frame)
        logger.debug(
            f"[Temporal] Frame pushed | event='{event}' "
            f"diff={diff:.4f} | buffer={len(self._frames)}"
        )
        return frame

    # ── Query API ─────────────────────────────────────────────────────────────

    def did_screen_change_after_action(self, threshold: float = 0.015) -> bool:
        """
        True if the last frame is meaningfully different from the one
        captured before the most recent non-idle event.

        Answers: "Did my last click / type / scroll have a visible effect?"
        """
        if len(self._frames) < 2:
            return False
        return self._frames[-1].diff_from_prev > threshold

    def is_stuck(self, n_frames: int = 3, threshold: float = 0.005) -> bool:
        """
        True if the last N frames are essentially identical.

        Signals: ICE is in an infinite loop, the UI is frozen, or the
        last N actions had no visible effect.
        """
        if len(self._frames) < n_frames:
            return False
        recent = list(self._frames)[-n_frames:]
        return all(f.diff_from_prev < threshold for f in recent[1:])

    def how_long_loading(self) -> float:
        """
        Return how many seconds a loading indicator has been continuously
        visible in OCR text.  Returns 0.0 if no loading indicator found.
        """
        now = time.monotonic()
        frames = list(self._frames)

        if not frames:
            return 0.0

        # Walk backwards until we find a frame WITHOUT loading text
        last_nonloading_ts: Optional[float] = None
        for frame in reversed(frames):
            if not any(k in frame.ocr_text.lower() for k in self._LOADING_KW):
                last_nonloading_ts = frame.timestamp
                break

        if last_nonloading_ts is None:
            # Every frame in history has loading text
            return now - frames[0].timestamp

        duration = now - last_nonloading_ts
        return max(0.0, duration)

    def last_screenshot(self) -> Optional[Image.Image]:
        """Return the most recently pushed screenshot, or None."""
        return self._frames[-1].screenshot if self._frames else None

    def last_ocr(self) -> str:
        """Return OCR text from the most recent frame."""
        return self._frames[-1].ocr_text if self._frames else ""

    def frame_count(self) -> int:
        """Number of frames currently stored."""
        return len(self._frames)

    def clear(self) -> None:
        """Reset the buffer (call at start of a new task)."""
        self._frames.clear()
        logger.debug("[Temporal] Frame buffer cleared.")

    # ── LLM context helper ────────────────────────────────────────────────────

    def summarize_for_llm(self) -> str:
        """
        Compact, token-efficient string describing current temporal state.
        Injected into the LLM prompt so the model knows what happened visually.

        Example output:
          "Frames: 5 | Last action: click | Screen changed: YES |
           Loading: 0.0s | Stuck: NO"
        """
        if not self._frames:
            return "No temporal frame history available."

        last    = self._frames[-1]
        changed = self.did_screen_change_after_action()
        stuck   = self.is_stuck()
        loading = self.how_long_loading()

        parts = [
            f"Frames tracked: {len(self._frames)}",
            f"Last event: {last.event}",
            f"Screen changed after action: {'YES ✓' if changed else 'NO ✗ — action may have missed'}",
        ]

        if stuck:
            parts.append("⚠ STUCK: screen unchanged for last 3 frames — possible loop")
        if loading > 1.0:
            parts.append(f"⏳ Loading visible for {loading:.1f}s — do NOT click yet")
        elif loading > 0.0:
            parts.append(f"Loading: {loading:.1f}s")

        return " | ".join(parts)


# ── Pixel diff helper (module-private) ───────────────────────────────────────

def _pixel_diff(img1: Image.Image, img2: Image.Image) -> float:
    """Fast 320×180 downsample pixel diff ratio."""
    try:
        size = (320, 180)
        a = np.array(img1.resize(size, Image.BILINEAR)).astype(np.int16)
        b = np.array(img2.resize(size, Image.BILINEAR)).astype(np.int16)
        return float(np.abs(a - b).mean() / 255.0)
    except Exception:
        return 0.0


# ── Process-wide singleton ────────────────────────────────────────────────────

_temporal: Optional[TemporalVision] = None


def get_temporal() -> TemporalVision:
    """
    Return the process-wide TemporalVision singleton.
    Creates it on first call (lazy init, no startup cost).
    """
    global _temporal
    if _temporal is None:
        _temporal = TemporalVision(capacity=10)
    return _temporal
