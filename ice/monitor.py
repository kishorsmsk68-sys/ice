"""
ice/monitor.py
──────────────
Advanced Background Screen Monitor for Ice AI (Phase 12).

Uses Structural Similarity Index (SSIM) instead of MSE for perceptually-aware
change detection. This handles slight brightness shifts and sub-pixel text
rendering differences much better than MSE, preventing false positives.

Runs in a daemon thread and fires ANOMALY_DETECTED events only when an
unexpected screen change happens WHILE the agent is mid-execution.

CPU optimizations (Phase 13):
- Skip capture entirely when ICE is speaking (TTS gate).
- Skip comparison when SSIM > 0.98 (screen unchanged, idle).
- Enforce minimum 1.5 s idle polling interval for integrated GPU relief.
"""

from __future__ import annotations

import threading
import time
from typing import Optional

import numpy as np
from loguru import logger
from PIL import Image

import ice.capture as capture
from ice.event_bus import bus, EventType

# Minimum sleep between idle captures — keeps CPU/GPU load low on integrated graphics.
_MIN_IDLE_INTERVAL: float = 1.5

# SSIM threshold: skip anomaly comparison when the screen is virtually identical.
_SSIM_SKIP_THRESHOLD: float = 0.98

# Fast Rust pre-gate: skip heavy SSIM if <0.5% of pixels shifted by >12 luma.
_FAST_DIFF_THRESHOLD: int = 12
_FAST_DIFF_SKIP_RATIO: float = 0.005


def _fast_frame_diff_ratio(prev_bytes: bytes, curr_bytes: bytes) -> Optional[float]:
    """Use compiled Rust `ice_core.frame_diff_ratio` (~2.7 ms @ 1080p) when available."""
    try:
        import ice_core
        return float(ice_core.frame_diff_ratio(prev_bytes, curr_bytes, _FAST_DIFF_THRESHOLD))
    except ImportError:
        return None


class ScreenMonitor:
    def __init__(self, fps: float = 1.0):
        self.fps = fps
        self._thread: Optional[threading.Thread] = None
        self._stop_event = threading.Event()

        self._is_agent_acting = False
        self._pre_action_frame: Optional[Image.Image] = None

        self._ssim_fn = None

    def _get_ssim(self):
        if self._ssim_fn is None:
            try:
                from skimage.metrics import structural_similarity
                self._ssim_fn = structural_similarity
            except ImportError:
                logger.warning("[Monitor] scikit-image not installed. Falling back to MSE.")
                self._ssim_fn = "mse"
        return self._ssim_fn

    def arm(self, baseline_frame: Image.Image) -> None:
        """Call JUST before executing an action."""
        self._pre_action_frame = baseline_frame
        self._is_agent_acting = True

    def disarm(self) -> None:
        """Call after an action completes."""
        self._is_agent_acting = False
        self._pre_action_frame = None

    def start(self):
        if self._thread is not None and self._thread.is_alive():
            return
        self._stop_event.clear()
        self._thread = threading.Thread(target=self._run, daemon=True, name="ScreenMonitor")
        self._thread.start()
        logger.info("[Monitor] Background screen monitoring started (SSIM-aware).")

    def stop(self):
        self._stop_event.set()
        if self._thread:
            self._thread.join(timeout=2.0)
        logger.info("[Monitor] Background screen monitoring stopped.")

    def _run(self):
        last_idle_frame: Optional[Image.Image] = None
        # Enforce minimum idle interval to reduce CPU/GPU load on integrated graphics.
        sleep_time = max(_MIN_IDLE_INTERVAL, 1.0 / self.fps)

        while not self._stop_event.is_set():
            time.sleep(sleep_time)

            try:
                # --- TTS gate: skip capture entirely while ICE is speaking ---
                try:
                    from ice.speak import is_speaking
                    if is_speaking():
                        logger.debug("[Monitor] Skipping capture — TTS in progress.")
                        continue
                except Exception:
                    pass  # speak module unavailable; proceed normally

                curr_frame = capture.grab(label="monitor_tick")

                if not self._is_agent_acting:
                    # --- Idle SSIM gate: skip comparison if screen unchanged ---
                    if last_idle_frame is not None:
                        arr_prev = np.array(last_idle_frame.convert("L"))
                        arr_curr = np.array(curr_frame.convert("L"))
                        fast_ratio = _fast_frame_diff_ratio(arr_prev.tobytes(), arr_curr.tobytes())
                        if fast_ratio is not None and fast_ratio < _FAST_DIFF_SKIP_RATIO:
                            logger.debug(f"[Monitor] Idle frame unchanged (fast_diff={fast_ratio:.4f}) — skip SSIM.")
                            continue
                        ssim_fn = self._get_ssim()
                        if ssim_fn == "mse":
                            mse = float(np.mean((arr_curr.astype(np.float32) - arr_prev.astype(np.float32)) ** 2))
                            idle_score = 1.0 - (mse / (255.0 * 255.0))
                        else:
                            idle_score, _ = ssim_fn(arr_prev, arr_curr, full=True)
                        if idle_score > _SSIM_SKIP_THRESHOLD:
                            logger.debug(f"[Monitor] Idle frame unchanged (SSIM={idle_score:.4f}) — skip.")
                            continue
                    last_idle_frame = curr_frame
                    continue

                baseline = self._pre_action_frame or last_idle_frame
                if baseline is None:
                    continue

                arr_before = np.array(baseline.convert("L"))
                arr_after  = np.array(curr_frame.convert("L"))

                fast_ratio = _fast_frame_diff_ratio(arr_before.tobytes(), arr_after.tobytes())
                if fast_ratio is not None and fast_ratio < _FAST_DIFF_SKIP_RATIO:
                    logger.debug(f"[Monitor] Screen unchanged during execution (fast_diff={fast_ratio:.4f}) — skip SSIM.")
                    continue

                ssim_fn = self._get_ssim()
                if ssim_fn == "mse":
                    mse = float(np.mean((arr_after.astype(np.float32) - arr_before.astype(np.float32)) ** 2))
                    score = 1.0 - (mse / (255.0 * 255.0))  # Normalize to 0-1 (1 is identical)
                else:
                    # win_size 7 is faster, usually default is 7 or 11
                    score, _ = ssim_fn(arr_before, arr_after, full=True)

                # --- SSIM skip: screen practically identical — nothing to report ---
                if score > _SSIM_SKIP_THRESHOLD:
                    logger.debug(f"[Monitor] Screen unchanged during execution (SSIM={score:.4f}) — skip.")
                    continue

                # Score 1.0 = identical, 0.0 = completely different
                # A sudden drop below 0.6 usually means a major popup or navigation event occurred.
                # Threshold of 0.60 allows for localized clicks/typing without triggering.
                if score < 0.60:
                    logger.warning(f"[Monitor] Unexpected massive screen change during execution (SSIM={score:.2f})")
                    bus.publish(EventType.ANOMALY_DETECTED, {"ssim": score})
                    # Navigation and app launch legitimately replace most of
                    # the frame. Rebase once so the same transition is not
                    # reported every few seconds while the action settles.
                    self._pre_action_frame = curr_frame
                    time.sleep(3.0)

            except Exception as e:
                logger.error(f"[Monitor] Loop error: {e}")
