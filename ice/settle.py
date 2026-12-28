"""
ice/settle.py
=============
UI Stability Detector — wait for the screen to stop changing before acting.

Problem solved
--------------
ICE takes a screenshot → sees a loading spinner → OmniParser detects a
"Please wait" overlay → ICE tries to click "Send" underneath it → fails.

This module captures 2–3 frames spaced 200 ms apart and compares them
with a fast pixel-diff. The agent only proceeds when consecutive frames
are sufficiently similar (UI has settled).

It NEVER hangs forever: a hard timeout returns the latest frame so the
agent can make a best-effort decision.

Usage
-----
    from ice.settle import wait_for_ui_stable, is_ui_stable

    # Before every click:
    screenshot = wait_for_ui_stable()
    elements = omniparser.detect(screenshot)
    ...

    # Quick one-shot check (non-blocking):
    stable, screenshot = is_ui_stable(threshold=0.02)
"""

from __future__ import annotations

import time
from typing import Tuple

import numpy as np
from loguru import logger
from PIL import Image


# ── Pixel diff helper ─────────────────────────────────────────────────────────

def pixel_diff_ratio(img1: Image.Image, img2: Image.Image) -> float:
    """
    Return the mean absolute pixel difference between two screenshots,
    normalised to [0, 1].  Uses a 640×360 downsample for speed.

    Values guide:
      < 0.005  → essentially identical (static UI)
      0.005–0.02 → minor animation (cursor blink, progress bar)
      > 0.02   → significant change (loading, transition, popup)
    """
    size = (640, 360)
    a = np.array(img1.resize(size, Image.BILINEAR)).astype(np.int16)
    b = np.array(img2.resize(size, Image.BILINEAR)).astype(np.int16)
    return float(np.abs(a - b).mean() / 255.0)


# ── Main public API ───────────────────────────────────────────────────────────

def wait_for_ui_stable(
    timeout: float = 6.0,
    threshold: float = 0.015,
    interval: float = 0.20,
    min_stable_frames: int = 2,
    label: str = "settle",
) -> Image.Image:
    """
    Poll screenshots until the screen stops changing.

    Returns the stable screenshot (ready for OmniParser + action).
    Falls back to the latest captured frame if timeout is reached.

    Args:
        timeout:           Max seconds to wait (default 6 s).
        threshold:         Max pixel-diff ratio to consider "stable" (0–1).
        interval:          Seconds between screenshot polls (default 0.20).
        min_stable_frames: How many consecutive stable frames before returning.
        label:             Tag for capture.grab() logging.

    Returns:
        PIL Image of the stable screen state.
    """
    import ice.capture as capture

    start = time.monotonic()
    prev = capture.grab(label=f"{label}_0")
    stable_count = 0

    while time.monotonic() - start < timeout:
        time.sleep(interval)
        curr = capture.grab(label=f"{label}_check")
        diff = pixel_diff_ratio(prev, curr)

        if diff < threshold:
            stable_count += 1
            logger.debug(
                f"[Settle] Stable frame {stable_count}/{min_stable_frames} "
                f"(diff={diff:.4f}, elapsed={time.monotonic()-start:.1f}s)"
            )
            if stable_count >= min_stable_frames:
                logger.info(
                    f"[Settle] ✓ UI stable after {time.monotonic()-start:.1f}s "
                    f"(diff={diff:.4f})"
                )
                return curr
        else:
            if stable_count > 0:
                logger.debug(f"[Settle] Reset stable counter (diff={diff:.4f})")
            stable_count = 0

        prev = curr

    elapsed = time.monotonic() - start
    logger.warning(
        f"[Settle] ⚠ Timeout after {elapsed:.1f}s — returning latest frame. "
        f"UI may still be loading."
    )
    return prev


def is_ui_stable(
    threshold: float = 0.015,
    interval: float = 0.20,
) -> Tuple[bool, Image.Image]:
    """
    Non-blocking single-pair check: take two frames 200 ms apart.

    Returns:
        (is_stable: bool, latest_screenshot: PIL Image)
    """
    import ice.capture as capture

    first = capture.grab(label="settle_check_a")
    time.sleep(interval)
    second = capture.grab(label="settle_check_b")
    diff = pixel_diff_ratio(first, second)
    stable = diff < threshold
    logger.debug(f"[Settle] is_ui_stable={stable} (diff={diff:.4f})")
    return stable, second


def wait_after_action(
    action_name: str = "",
    timeout: float = 4.0,
    threshold: float = 0.015,
) -> Image.Image:
    """
    Post-action settle: wait for the screen to CHANGE first (showing the
    action had an effect), then wait for it to stabilise.

    Use this AFTER executing a click/type — not before.

    Args:
        action_name: For log labelling.
        timeout:     Max total wait time.
        threshold:   Pixel diff threshold for "stable".

    Returns:
        Stable PIL screenshot after the action's effect has settled.
    """
    import ice.capture as capture

    start = time.monotonic()
    pre = capture.grab(label=f"post_action_{action_name}_pre")
    changed = False

    # Phase 1: wait for screen to change (action had effect)
    while time.monotonic() - start < timeout / 2:
        time.sleep(0.15)
        curr = capture.grab(label=f"post_action_{action_name}_wait")
        if pixel_diff_ratio(pre, curr) > 0.008:
            changed = True
            logger.debug(f"[Settle] Screen changed after '{action_name}'")
            break

    if not changed:
        logger.debug(f"[Settle] Screen did NOT change after '{action_name}' — possible no-op")

    # Phase 2: wait for screen to stabilise
    remaining = timeout - (time.monotonic() - start)
    return wait_for_ui_stable(
        timeout=max(remaining, 1.5),
        threshold=threshold,
        label=f"post_{action_name}",
    )
