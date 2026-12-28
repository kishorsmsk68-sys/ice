"""
ice/speak.py
────────────
Text-to-Speech (TTS) module with thread-safe speech serialization.

Backend priority (highest → lowest):
  1. Cartesia cloud TTS   — ultra-low latency (~80ms), full-duplex interrupt support
                            Active when LIVEKIT_ENABLED=true and CARTESIA_API_KEY set.
  2. Kokoro ONNX (local)  — high quality, 300-500ms latency
  3. Piper (local)        — reliable fallback, ~800ms latency
  4. Windows SAPI         — always available last resort

Speech Serialization:
  All synchronous and asynchronous speech requests (`say`, `say_async`,
  `say_async_acknowledgment`) route through a singleton `SpeechSerializer`.
  This enforces FIFO sequencing, eliminates overlapping audio / subprocess
  collisions, performs queue deduplication, supports urgent speech preemptions,
  and keeps TTS guard mic-echo suppression strictly active across all queued items.
"""

from __future__ import annotations

import collections
import io
import os
import shutil
import subprocess
import sys
import threading
import time
import wave
from pathlib import Path
from typing import Optional, Any

import sounddevice as sd
import numpy as np
from loguru import logger

from ice.config import cfg
from ice.tts_guard import set_speaking, reset_speaking, is_speaking as _guard_is_speaking


_kokoro = None
_kokoro_attempted = False
_piper_model_warning_logged = False


def _speech_profile(text: str) -> tuple[str, float]:
    """Return a natural adult-male voice and context-sensitive delivery speed."""
    value = text.lower().strip()
    voice = cfg.piper.voice or "am_michael"
    speed = cfg.piper.base_speed
    if not cfg.piper.adaptive:
        return voice, speed
    if any(word in value for word in ("approval", "permission", "allow", "decline", "error", "failed", "issue", "warning")):
        speed = min(speed, 0.88)
    elif any(word in value for word in ("completed", "done", "success", "ready", "hello", "hi")):
        speed = max(speed, 1.03)
    return voice, max(0.75, min(speed, 1.15))


def _load_kokoro():
    global _kokoro, _kokoro_attempted
    if _kokoro is None and not _kokoro_attempted:
        _kokoro_attempted = True
        try:
            from kokoro_onnx import Kokoro
            from ice.config import cfg
            model_path = cfg.root_dir / "kokoro-v0_19.onnx"
            voices_bin = cfg.root_dir / "voices.bin"
            voices_path = voices_bin if voices_bin.exists() else (cfg.root_dir / "voices.json")
            if model_path.exists() and voices_path.exists():
                logger.debug("[TTS] Loading Kokoro TTS (ONNX)...")
                _kokoro = Kokoro(str(model_path), str(voices_path))
                logger.success("[TTS] Kokoro TTS loaded.")
        except Exception as e:
            logger.warning(f"[TTS] Kokoro unavailable; using Windows speech fallback: {e}")


def _find_piper() -> Optional[Path]:
    """
    Locate the piper executable.
    Checks: (1) PATH, (2) pip Scripts dir (where piper-tts installs it),
            (3) project root /bin/piper.exe, (4) project root /piper.exe
    """
    found = shutil.which("piper")
    if found:
        return Path(found)

    import site
    try:
        user_site = Path(site.getusersitepackages())
        for scripts_dir in [
            user_site.parent / "Scripts",
            Path(sys.executable).parent / "Scripts",
            Path(sys.prefix) / "Scripts",
        ]:
            pip_piper = scripts_dir / "piper.exe"
            if pip_piper.exists():
                logger.debug(f"[TTS] Found piper at {pip_piper}")
                return pip_piper
    except Exception:
        pass

    for candidate in [cfg.root_dir / "bin" / "piper.exe", cfg.root_dir / "piper.exe"]:
        if candidate.exists():
            return candidate

    return None


def _play_raw_pcm(data: bytes, sample_rate: int = 22050, interrupt_event: Optional[threading.Event] = None) -> None:
    """
    Play raw 16-bit signed PCM bytes through sounddevice.

    Args:
        data:            Raw PCM byte string from Piper.
        sample_rate:     Must match Piper model's output rate (22050 Hz default).
        interrupt_event: Optional event to abort playback early.
    """
    if not data:
        return
    if interrupt_event and interrupt_event.is_set():
        return
    try:
        audio = np.frombuffer(data, dtype=np.int16).astype(np.float32) / 32768.0
        sd.play(audio, samplerate=sample_rate, blocking=True)
        logger.debug("[TTS] Playback complete.")
    except Exception as exc:
        logger.error(f"[TTS] Audio playback error: {exc}")


class SpeechItem:
    """An individual speech request managed by the SpeechSerializer."""
    def __init__(
        self,
        text: str,
        urgent: bool = False,
        interrupt: bool = False,
        dedup: bool = True,
    ):
        self.text = text
        self.urgent = urgent
        self.interrupt = interrupt
        self.dedup = dedup
        self.normalized_text = " ".join(text.strip().lower().split())
        self.done_event = threading.Event()
        self.cancelled = False
        self.created_at = time.monotonic()


class SpeechSerializer:
    """
    Thread-safe Speech Serializer (FIFO speech queue with a dedicated worker thread).

    Ensures that parallel say(...), say_async(...), and say_async_acknowledgment(...)
    calls NEVER play audio at the same time or launch overlapping PowerShell/Cartesia
    playback processes.

    Key Features:
      • Strict FIFO serialization of all speech playback requests.
      • Queue deduplication: drops duplicate requests queued or recently spoken within window.
      • Interrupt priority: user speech interrupt or urgent speech stops prior speech immediately.
      • TTS Guard holding: holds set_speaking(True) across consecutive queued speech items
        so mic echo suppression remains strictly True with zero gap between queued items.
    """
    def __init__(self):
        self._lock = threading.RLock()
        self._cond = threading.Condition(self._lock)
        self._queue: collections.deque[SpeechItem] = collections.deque()
        self._worker_thread: Optional[threading.Thread] = None
        self._running = True
        self._current_item: Optional[SpeechItem] = None
        self._current_proc: Optional[subprocess.Popen] = None
        self._interrupt_event = threading.Event()
        self._last_spoken_text: str = ""
        self._last_spoken_time: float = 0.0
        self._speaking_held: bool = False
        self._start_worker()

    def _start_worker(self) -> None:
        if self._worker_thread is None or not self._worker_thread.is_alive():
            self._running = True
            self._worker_thread = threading.Thread(
                target=self._worker_loop,
                daemon=True,
                name="ICE-SpeechSerializer"
            )
            self._worker_thread.start()

    def is_speaking(self) -> bool:
        """Returns True if the worker is speaking or has pending items in the queue."""
        with self._lock:
            return self._speaking_held or (self._current_item is not None) or (len(self._queue) > 0)

    def queue_size(self) -> int:
        """Return the number of queued speech items waiting to be processed."""
        with self._lock:
            return len(self._queue)

    def is_duplicate(self, norm_text: str, dedup: bool) -> bool:
        """Check if norm_text is currently active, queued, or spoken within duplicate window."""
        if not dedup or not norm_text:
            return False
        with self._lock:
            if self._current_item and not self._current_item.cancelled:
                if self._current_item.normalized_text == norm_text:
                    return True
            for it in self._queue:
                if not it.cancelled and it.normalized_text == norm_text:
                    return True
            if self._last_spoken_text == norm_text and (time.monotonic() - self._last_spoken_time < 1.5):
                return True
        return False

    def enqueue(
        self,
        text: str,
        urgent: bool = False,
        interrupt: bool = False,
        dedup: bool = True,
    ) -> Optional[SpeechItem]:
        """
        Enqueue speech text into the serializer.
        Returns the SpeechItem (with done_event), or None if deduplicated.
        """
        self._start_worker()
        norm_text = " ".join(text.strip().lower().split())
        if not norm_text:
            return None

        if interrupt:
            self.interrupt()

        with self._cond:
            if not urgent and self.is_duplicate(norm_text, dedup):
                logger.debug(f"[SpeechSerializer] Deduplicating speech request: '{text[:60]}'")
                return None

            if urgent:
                self._interrupt_current()
                while self._queue:
                    dropped = self._queue.popleft()
                    dropped.cancelled = True
                    dropped.done_event.set()
                self._interrupt_event.clear()

            item = SpeechItem(text, urgent=urgent, interrupt=interrupt, dedup=dedup)

            if not self._current_item:
                self._interrupt_event.clear()

            if urgent:
                self._queue.appendleft(item)
            else:
                self._queue.append(item)

            if not self._speaking_held:
                self._speaking_held = True
                set_speaking(True)

            self._cond.notify_all()
            return item

    def say(
        self,
        text: str,
        urgent: bool = False,
        interrupt: bool = False,
        dedup: bool = True,
        timeout: float = 60.0,
    ) -> bool:
        """
        Synchronously speak text. Enqueues and blocks until speech finishes or is cancelled.
        """
        if not text or not text.strip():
            return True

        if threading.current_thread() == self._worker_thread:
            self._play_speech_direct(text)
            return True

        item = self.enqueue(text, urgent=urgent, interrupt=interrupt, dedup=dedup)
        if item is None:
            return True

        finished = item.done_event.wait(timeout=timeout)
        if not finished:
            logger.warning(f"[SpeechSerializer] Timed out waiting for speech: '{text[:60]}'")
            return False
        return not item.cancelled

    def interrupt(self) -> None:
        """Immediately stop active playback and cancel all queued items."""
        with self._cond:
            self._interrupt_event.set()

            while self._queue:
                item = self._queue.popleft()
                item.cancelled = True
                item.done_event.set()

            self._interrupt_current()

            if self._speaking_held:
                self._speaking_held = False
            reset_speaking()

            self._cond.notify_all()

    def _interrupt_current(self) -> None:
        """Abort currently playing audio / process."""
        if self._current_item:
            self._current_item.cancelled = True
            self._current_item.done_event.set()

        if self._current_proc:
            try:
                self._current_proc.kill()
            except Exception:
                pass
            self._current_proc = None

        try:
            sd.stop()
        except Exception:
            pass

        try:
            from ice.livekit_voice import _interrupt_event as _lk_event
            _lk_event.set()
        except Exception:
            pass

    def _worker_loop(self) -> None:
        """Dedicated background thread loop processing speech items strictly FIFO."""
        logger.debug("[SpeechSerializer] Worker loop started.")
        while self._running:
            with self._cond:
                while self._running and not self._queue:
                    if self._speaking_held:
                        self._speaking_held = False
                        set_speaking(False)
                    self._cond.wait(timeout=1.0)

                if not self._running:
                    break

                item = self._queue.popleft()
                self._current_item = item

                if not self._speaking_held:
                    self._speaking_held = True
                    set_speaking(True)

            try:
                if not item.cancelled and not self._interrupt_event.is_set():
                    self._play_speech_direct(item.text)
                    with self._lock:
                        self._last_spoken_text = item.normalized_text
                        self._last_spoken_time = time.monotonic()
            except Exception as exc:
                logger.error(f"[SpeechSerializer] Unhandled error during speech playback: {exc}")
            finally:
                item.done_event.set()
                with self._cond:
                    self._current_item = None
                    self._current_proc = None
                    if not self._queue and self._speaking_held:
                        self._speaking_held = False
                        set_speaking(False)

    def _play_speech_direct(self, text: str) -> None:
        """Internal playback dispatch: Cartesia -> Kokoro -> Piper -> Windows."""
        if not text.strip():
            return

        # ── Humanize before speaking ──────────────────────────────────────────
        try:
            from ice.humanizer import humanize_response
            text = humanize_response(text)
            if not text.strip():
                return
        except Exception:
            pass

        # ── Broadcast to UI Server chat & update world state ──────────────────
        try:
            from ice.ui_server import get_ui
            get_ui().emit("speech", text)
        except Exception:
            pass

        try:
            from ice.world_model import get_world_state
            ws = get_world_state()
            if ws:
                ws.last_speech = text
        except Exception:
            pass

        if self._interrupt_event.is_set():
            return

        # ── 1. Cartesia (cloud, ultra-low latency, interrupt-aware) ───────────
        try:
            if cfg.livekit.enabled and cfg.livekit.cartesia_api_key:
                from ice.livekit_voice import say_via_cartesia
                if say_via_cartesia(text, cfg.livekit.cartesia_api_key):
                    return
                logger.warning("[TTS] Cartesia returned no audio; falling back to local TTS.")
        except Exception as exc:
            logger.warning(f"[TTS] Cartesia failed ({exc}), falling back to Kokoro.")

        if self._interrupt_event.is_set():
            return

        # ── 2. Kokoro ONNX (local, high quality) ─────────────────────────────
        _load_kokoro()
        global _kokoro
        if _kokoro is not None:
            try:
                logger.debug(f"[TTS] Synthesizing via Kokoro: '{text[:80]}{'…' if len(text) > 80 else ''}'")
                voice, speed = _speech_profile(text)
                samples, sample_rate = _kokoro.create(text, voice=voice, speed=speed, lang="en-us")
                if not self._interrupt_event.is_set():
                    sd.play(samples, sample_rate)
                    sd.wait()
                return
            except Exception as exc:
                logger.error(f"[TTS] Kokoro synthesis error: {exc}. Falling back.")

        if self._interrupt_event.is_set():
            return

        # ── 3. Piper subprocess ───────────────────────────────────────────────
        piper_bin = _find_piper()
        model_path = cfg.piper.model_path
        config_path = cfg.piper.config_path

        if not piper_bin or not model_path.exists():
            if not piper_bin:
                logger.warning("[TTS] Piper binary not found; using Windows speech fallback.")
            else:
                global _piper_model_warning_logged
                if not _piper_model_warning_logged:
                    logger.warning(f"[TTS] Piper model not found at {model_path}; using Windows speech fallback.")
                    _piper_model_warning_logged = True
            self._say_windows_direct(text)
            return

        cmd = [
            str(piper_bin),
            "--model", str(model_path),
            "--output-raw",
        ]
        if config_path.exists():
            cmd += ["--config", str(config_path)]

        logger.debug(f"[TTS] Synthesizing: '{text[:80]}{'…' if len(text) > 80 else ''}'")

        proc = None
        try:
            proc = subprocess.Popen(
                cmd,
                stdin=subprocess.PIPE,
                stdout=subprocess.PIPE,
                stderr=subprocess.PIPE,
            )
            with self._lock:
                self._current_proc = proc

            stdout, stderr = proc.communicate(input=text.encode("utf-8"), timeout=30)
            with self._lock:
                self._current_proc = None

            if proc.returncode != 0:
                logger.error(f"[TTS] Piper error: {stderr.decode(errors='replace')}")
                self._say_windows_direct(text)
                return

            if not self._interrupt_event.is_set():
                _play_raw_pcm(stdout, interrupt_event=self._interrupt_event)
        except subprocess.TimeoutExpired:
            logger.error("[TTS] Piper timed out.")
            if proc:
                try:
                    proc.kill()
                except Exception:
                    pass
            self._say_windows_direct(text)
        except Exception as exc:
            logger.error(f"[TTS] Unexpected error: {exc}")
            self._say_windows_direct(text)
        finally:
            with self._lock:
                if self._current_proc is proc:
                    self._current_proc = None

    def _say_windows_direct(self, text: str) -> None:
        """Use built-in Windows SAPI with process tracking for interruptibility."""
        if self._interrupt_event.is_set():
            return
        if os.name != "nt":
            print(f"\n[TTS] {text}\n")
            return
        powershell = shutil.which("powershell") or shutil.which("pwsh")
        if not powershell:
            print(f"\n[TTS] {text}\n")
            return
        voice, speed = _speech_profile(text)
        sapi_rate = int(round((speed - 1.0) * 10))
        script = (
            "Add-Type -AssemblyName System.Speech; "
            "$s=New-Object System.Speech.Synthesis.SpeechSynthesizer; "
            "$male=$s.GetInstalledVoices() | Where-Object { $_.VoiceInfo.Gender -eq 'Male' } | Select-Object -First 1; "
            "if ($male) { $s.SelectVoice($male.VoiceInfo.Name) }; "
            f"$s.Rate={sapi_rate}; $s.Volume=92; "
            "$t=[Console]::In.ReadToEnd(); $s.Speak($t)"
        )
        proc = None
        try:
            proc = subprocess.Popen(
                [powershell, "-NoProfile", "-NonInteractive", "-Command", script],
                stdin=subprocess.PIPE,
                stdout=subprocess.DEVNULL,
                stderr=subprocess.PIPE,
                text=True,
                encoding="utf-8",
            )
            with self._lock:
                self._current_proc = proc

            _, stderr = proc.communicate(input=text, timeout=30)
            with self._lock:
                self._current_proc = None

            if proc.returncode != 0:
                error = (stderr or "").strip()
                logger.error(f"[TTS] Windows speech returned {proc.returncode}: {error[:240]}")
            else:
                logger.debug("[TTS] Windows speech playback complete.")
        except subprocess.TimeoutExpired:
            logger.error("[TTS] Windows speech timed out.")
            if proc:
                try:
                    proc.kill()
                except Exception:
                    pass
        except Exception as exc:
            logger.error(f"[TTS] Windows speech fallback failed: {exc}")
            print(f"\n[TTS] {text}\n")
        finally:
            with self._lock:
                if self._current_proc is proc:
                    self._current_proc = None


# ── Global Singleton Speech Serializer ────────────────────────────────────────
speech_serializer = SpeechSerializer()


def is_speaking() -> bool:
    """
    Check if ICE TTS is currently active or within post-speech tail-silence window.
    Thread-safe state query for full-duplex acoustic echo cancellation and mic gating.
    """
    return _guard_is_speaking() or speech_serializer.is_speaking()


def say(text: str, urgent: bool = False, interrupt: bool = False, dedup: bool = True) -> None:
    """
    Speak `text` aloud. Serialized through the FIFO SpeechSerializer to guarantee
    that parallel tasks or Butler acknowledgments NEVER play audio at the same time.
    """
    if not text or not text.strip():
        return
    speech_serializer.say(text, urgent=urgent, interrupt=interrupt, dedup=dedup)


def say_async(text: str, urgent: bool = False, interrupt: bool = False, dedup: bool = True) -> threading.Thread:
    """Execute speech asynchronously on a daemon thread so caller does not block."""
    t = threading.Thread(
        target=say,
        args=(text,),
        kwargs={"urgent": urgent, "interrupt": interrupt, "dedup": dedup},
        daemon=True,
        name="ICE-AsyncSpeech"
    )
    t.start()
    return t


def stop_speaking() -> None:
    """Immediately halt any active speech and discard all pending speech items in the queue."""
    speech_serializer.interrupt()


def interrupt_speech() -> None:
    """Alias for stop_speaking."""
    stop_speaking()


def _say_windows(text: str) -> None:
    """Public fallback helper routing through serializer's Windows SAPI implementation."""
    speech_serializer._say_windows_direct(text)


def get_butler_acknowledgment(goal: str) -> str:
    """Generate a dignified, contextual Butler acknowledgment based on user goal."""
    g = goal.lower().strip()
    if any(k in g for k in ("youtube", "video", "play", "song", "music", "spotify")):
        return "Right away, sir. Pulling up your media now."
    if any(k in g for k in ("search", "google", "find", "look up", "research")):
        return "On it, sir. Searching that for you now."
    if any(k in g for k in ("open", "launch", "start", "bring up")):
        return "Certainly, sir. Launching that for you right now."
    if any(k in g for k in ("close", "quit", "exit", "shut", "kill")):
        return "Understood, sir. Closing that immediately."
    if any(k in g for k in ("email", "mail", "gmail", "inbox", "message")):
        return "Investigating your messages now, sir."
    if any(k in g for k in ("type", "write", "note", "notepad", "draft")):
        return "At once, sir. Taking care of that."
    return "Right away, sir. Working on that now."


def say_async_acknowledgment(goal: str, urgent: bool = False, interrupt: bool = False) -> threading.Thread:
    """
    Deliver an immediate conversational acknowledgment in ~200-300ms.
    Fires on a background daemon thread while the cognitive kernel plans in parallel.
    Serialized through SpeechSerializer to prevent voice collisions with task execution.
    """
    ack_text = get_butler_acknowledgment(goal)
    logger.info(f"[Butler] Immediate acknowledgment dispatched: '{ack_text}'")
    return say_async(ack_text, urgent=urgent, interrupt=interrupt, dedup=True)
