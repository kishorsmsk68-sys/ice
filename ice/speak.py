"""
ice/speak.py
────────────
Text-to-Speech (TTS) module.

Backend priority (highest → lowest):
  1. Cartesia cloud TTS   — ultra-low latency (~80ms), full-duplex interrupt support
                            Active when LIVEKIT_ENABLED=true and CARTESIA_API_KEY set.
  2. Kokoro ONNX (local)  — high quality, 300-500ms latency
  3. Piper (local)        — reliable fallback, ~800ms latency
  4. Windows SAPI         — always available last resort
"""

from __future__ import annotations

import io
import os
import shutil
import subprocess
import sys
import wave
from pathlib import Path
from typing import Optional

import sounddevice as sd
import numpy as np
from loguru import logger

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
            voices_path = cfg.root_dir / "voices.json"
            if model_path.exists() and voices_path.exists():
                logger.debug("[TTS] Loading Kokoro TTS (ONNX)...")
                _kokoro = Kokoro(str(model_path), str(voices_path))
                logger.success("[TTS] Kokoro TTS loaded.")
        except Exception as e:
            logger.warning(f"[TTS] Kokoro unavailable; using Windows speech fallback: {e}")

from ice.config import cfg


def _find_piper() -> Optional[Path]:
    """
    Locate the piper executable.
    Checks: (1) PATH, (2) pip Scripts dir (where piper-tts installs it),
            (3) project root /bin/piper.exe, (4) project root /piper.exe
    """
    import shutil
    import sys

    found = shutil.which("piper")
    if found:
        return Path(found)

    # Windows Store Python layout:
    #   site-packages → ...Python311\site-packages
    #   Scripts       → ...Python311\Scripts   (one level up from site-packages)
    import site
    user_site = Path(site.getusersitepackages())        # …\Python311\site-packages
    for scripts_dir in [
        user_site.parent / "Scripts",                   # …\Python311\Scripts  ← correct
        Path(sys.executable).parent / "Scripts",        # fallback
        Path(sys.prefix) / "Scripts",                   # fallback
    ]:
        pip_piper = scripts_dir / "piper.exe"
        if pip_piper.exists():
            logger.debug(f"[TTS] Found piper at {pip_piper}")
            return pip_piper

    for candidate in [cfg.root_dir / "bin" / "piper.exe", cfg.root_dir / "piper.exe"]:
        if candidate.exists():
            return candidate

    return None


def say(text: str) -> None:
    """
    Speak `text` aloud. Backend priority:
      1. Cartesia (when LIVEKIT_ENABLED=true)
      2. Kokoro ONNX
      3. Piper subprocess
      4. Windows SAPI
    """
    if not text.strip():
        return

    # ── Broadcast to UI Server chat & update world state ──────────────────────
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

    # ── 1. Cartesia (cloud, ultra-low latency, interrupt-aware) ───────────────
    try:
        if cfg.livekit.enabled and cfg.livekit.cartesia_api_key:
            from ice.livekit_voice import say_via_cartesia
            if say_via_cartesia(text, cfg.livekit.cartesia_api_key):
                return
            logger.warning("[TTS] Cartesia returned no audio; falling back to local TTS.")
    except Exception as exc:
        logger.warning(f"[TTS] Cartesia failed ({exc}), falling back to Kokoro.")

    # ── 2. Kokoro ONNX (local, high quality) ─────────────────────────────────
    _load_kokoro()
    global _kokoro
    if _kokoro is not None:
        try:
            logger.debug(f"[TTS] Synthesizing via Kokoro: '{text[:80]}{'…' if len(text) > 80 else ''}'")
            voice, speed = _speech_profile(text)
            samples, sample_rate = _kokoro.create(text, voice=voice, speed=speed, lang="en-us")
            sd.play(samples, sample_rate)
            sd.wait()
            return
        except Exception as exc:
            logger.error(f"[TTS] Kokoro synthesis error: {exc}. Falling back.")


    piper_bin = _find_piper()
    model_path = cfg.piper.model_path
    config_path = cfg.piper.config_path

    # ── Graceful fallback ─────────────────────────────────────────────────────
    if not piper_bin:
        logger.warning("[TTS] Piper binary not found; using Windows speech fallback.")
        _say_windows(text)
        return

    if not model_path.exists():
        global _piper_model_warning_logged
        if not _piper_model_warning_logged:
            logger.warning(f"[TTS] Piper model not found at {model_path}; using Windows speech fallback.")
            _piper_model_warning_logged = True
        _say_windows(text)
        return

    # ── Synthesize via subprocess ─────────────────────────────────────────────
    cmd = [
        str(piper_bin),
        "--model", str(model_path),
        "--output-raw",   # raw 16-bit PCM on stdout
    ]
    if config_path.exists():
        cmd += ["--config", str(config_path)]

    logger.debug(f"[TTS] Synthesizing: '{text[:80]}{'…' if len(text) > 80 else ''}'")

    try:
        result = subprocess.run(
            cmd,
            input=text.encode("utf-8"),
            capture_output=True,
            timeout=30,
        )
        if result.returncode != 0:
            logger.error(f"[TTS] Piper error: {result.stderr.decode(errors='replace')}")
            _say_windows(text)
            return

        _play_raw_pcm(result.stdout)

    except subprocess.TimeoutExpired:
        logger.error("[TTS] Piper timed out.")
        _say_windows(text)
    except Exception as exc:
        logger.error(f"[TTS] Unexpected error: {exc}")
        _say_windows(text)


def _say_windows(text: str) -> None:
    """Use built-in Windows SAPI when Piper is not installed/configured."""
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
    try:
        result = subprocess.run(
            [powershell, "-NoProfile", "-NonInteractive", "-Command", script],
            input=text, text=True, encoding="utf-8", stdout=subprocess.DEVNULL,
            stderr=subprocess.PIPE, timeout=30, check=False,
        )
        if result.returncode != 0:
            error = (result.stderr or "").strip()
            logger.error(f"[TTS] Windows speech returned {result.returncode}: {error[:240]}")
        else:
            logger.debug("[TTS] Windows speech playback complete.")
    except Exception as exc:
        logger.error(f"[TTS] Windows speech fallback failed: {exc}")
        print(f"\n[TTS] {text}\n")


def _play_raw_pcm(data: bytes, sample_rate: int = 22050) -> None:
    """
    Play raw 16-bit signed PCM bytes through sounddevice.

    Args:
        data:        Raw PCM byte string from Piper.
        sample_rate: Must match Piper model's output rate (22050 Hz default).
    """
    if not data:
        return
    audio = np.frombuffer(data, dtype=np.int16).astype(np.float32) / 32768.0
    sd.play(audio, samplerate=sample_rate, blocking=True)
    logger.debug("[TTS] Playback complete.")
