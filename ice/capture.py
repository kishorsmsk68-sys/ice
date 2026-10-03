"""
ice/capture.py
--------------
Production-grade screen capture module with tensor-based screenshot memory.

Design:
  - grab()        -> captures current screen as PIL Image and records in ScreenMemory
  - ScreenMemory  -> fixed-size ring buffer of numpy tensors (last N screenshots)
  - to_bytes()    -> encode PIL Image to bytes for API upload
  - to_base64()   -> encode PIL Image directly to base64 string for vision APIs
  - save_debug()  -> persist a screenshot to disk for debugging

Capture strategy (3-tier fallback):
  1. mss.MSS  - fastest, works in most desktop sessions
  2. PIL.ImageGrab.grab() - fallback, works when mss BitBlt fails
  3. Blank frame - last resort, prevents crashes but marks degraded state
"""

from __future__ import annotations

import base64
import io
from collections import deque
from datetime import datetime, timezone
from typing import Optional

import mss
import mss.tools
import numpy as np
from PIL import Image
from loguru import logger

from ice.config import cfg


# -- Tensor Screenshot Memory --------------------------------------------------

class ScreenMemory:
    """
    A fixed-size ring buffer storing the last `capacity` screenshots as
    (numpy_array, timestamp, label) tuples.

    The numpy arrays are uint8 RGB tensors of shape (H, W, 3),
    equivalent to a simple visual tensor representation.

    Usage:
        mem = get_memory()
        mem.push(pil_image, label="step_1")
        frames = mem.get_recent(3)
    """

    def __init__(self, capacity: int = 20) -> None:
        self.capacity = capacity
        self._frames: deque[dict] = deque(maxlen=capacity)

    def push(self, image: Image.Image, label: str = "") -> None:
        """
        Store a screenshot as a numpy uint8 tensor in the ring buffer.

        Args:
            image: PIL Image to store.
            label: Optional label (e.g. step number or goal).
        """
        arr = np.array(image.convert("RGB"), dtype=np.uint8)  # shape: (H, W, 3)
        self._frames.append({
            "tensor": arr,
            "shape": arr.shape,
            "timestamp": datetime.now(timezone.utc).isoformat(),
            "label": label,
        })

    def get_recent(self, n: int = 1) -> list[dict]:
        """Return the last `n` stored frames as a list of dicts."""
        frames = list(self._frames)
        return frames[-n:] if n <= len(frames) else frames

    def get_last_image(self) -> Image.Image | None:
        """Retrieve the most recent screenshot as a PIL Image."""
        if not self._frames:
            return None
        arr = self._frames[-1]["tensor"]
        return Image.fromarray(arr)

    def get_numpy_stack(self, n: int = 4) -> np.ndarray | None:
        """
        Returns a stacked numpy array of shape (n, H, W, 3) for the last n frames.
        Useful for temporal analysis or feeding into a vision model.
        """
        frames = self.get_recent(n)
        if not frames:
            return None
        arrays = [f["tensor"] for f in frames]
        # Pad if fewer than n frames available
        while len(arrays) < n:
            arrays.insert(0, arrays[0])
        return np.stack(arrays[:n], axis=0)

    def clear(self) -> None:
        """Clear all stored frames."""
        self._frames.clear()

    @property
    def count(self) -> int:
        return len(self._frames)

    def __repr__(self) -> str:
        return f"ScreenMemory(count={self.count}/{self.capacity})"


# -- Module-level singleton ----------------------------------------------------
_memory: ScreenMemory | None = None
_capture_degraded_warned: bool = False  # Rate-limit the DEGRADED warning to once per session


def get_memory() -> ScreenMemory:
    """Return the global ScreenMemory singleton."""
    global _memory
    if _memory is None:
        _memory = ScreenMemory(capacity=20)
    return _memory


# -- Core capture --------------------------------------------------------------

def grab(
    monitor_index: Optional[int] = None,
    label: str = "",
    store: bool = True,
) -> Image.Image:
    """
    Capture the specified monitor and return a PIL Image (RGB).
    Also pushes the frame into ScreenMemory unless store=False.

    Uses a 3-tier fallback strategy:
      1. mss.MSS  — fastest, uses BitBlt
      2. PIL.ImageGrab.grab() — works even when BitBlt is unavailable
      3. Blank dark frame — prevents agent crashes, marks degraded state

    Args:
        monitor_index: 1-based monitor number. Defaults to cfg.agent.capture_monitor.
        label:         Optional label for ScreenMemory entry.
        store:         If True, push captured frame into ScreenMemory.

    Returns:
        A PIL.Image.Image in RGB mode.
    """
    idx = monitor_index if monitor_index is not None else cfg.agent.capture_monitor

    # --- Strategy 1: mss.MSS (fastest) ---
    try:
        with mss.MSS() as sct:
            monitors = sct.monitors
            if idx >= len(monitors):
                logger.warning(f"Monitor {idx} not found (max {len(monitors)-1}). Using monitor 1.")
                idx = 1
            monitor = monitors[idx]
            raw = sct.grab(monitor)

        img = Image.frombytes("RGB", raw.size, raw.bgra, "raw", "BGRX")
        logger.debug(f"[Capture] Monitor {idx}: {img.size[0]}x{img.size[1]}px (mss)")

        if store:
            get_memory().push(img, label=label)
        return img

    except Exception as mss_exc:
        logger.debug(f"[Capture] mss failed ({mss_exc}), trying PIL.ImageGrab...")

    # --- Strategy 2: PIL.ImageGrab (GDI, works in most Windows sessions) ---
    try:
        from PIL import ImageGrab
        img = ImageGrab.grab(all_screens=False)
        img = img.convert("RGB")
        logger.debug(f"[Capture] ImageGrab fallback: {img.size[0]}x{img.size[1]}px")

        if store:
            get_memory().push(img, label=label)
        return img

    except Exception as grab_exc:
        logger.warning(f"[Capture] ImageGrab also failed ({grab_exc}). Using blank frame.")

    # --- Strategy 3: Blank fallback (prevents crash) ---
    global _capture_degraded_warned
    if not _capture_degraded_warned:
        logger.warning(
            "[Capture] DEGRADED: All capture methods failed (mss + ImageGrab). "
            "Agent vision is impaired. This is normal when running without a desktop session. "
            "This warning will not repeat."
        )
        _capture_degraded_warned = True
    fallback = Image.new("RGB", (1920, 1080), color=(20, 20, 30))
    if store:
        get_memory().push(fallback, label=f"{label}_fallback")
    return fallback


# -- Encoding helpers ----------------------------------------------------------

def to_bytes(image: Image.Image, fmt: str = "PNG") -> bytes:
    """
    Encode a PIL Image to raw bytes.

    Args:
        image: Source PIL Image.
        fmt:   Output format - 'PNG' (lossless) or 'JPEG' (smaller).

    Returns:
        Encoded image bytes.
    """
    buf = io.BytesIO()
    if fmt.upper() == "JPEG":
        image.save(buf, format="JPEG", quality=85)
    else:
        image.save(buf, format="PNG")
    return buf.getvalue()


def to_base64(image: Image.Image, fmt: str = "PNG") -> str:
    """
    Encode a PIL Image directly to a base64 string for use in vision API calls.

    Args:
        image: Source PIL Image.
        fmt:   'PNG' or 'JPEG'.

    Returns:
        Base64-encoded string.
    """
    return base64.b64encode(to_bytes(image, fmt)).decode("utf-8")


def save_debug(image: Image.Image, name: str = "capture") -> None:
    """Save a screenshot to logs/ for debugging."""
    path = cfg.logs_dir / f"{name}.png"
    try:
        cfg.logs_dir.mkdir(parents=True, exist_ok=True)
        image.save(path)
        logger.debug(f"[Capture] Debug screenshot saved -> {path}")
    except Exception as exc:
        logger.warning(f"[Capture] Could not save debug screenshot: {exc}")
