"""
ice/livekit_voice.py
────────────────────
Full-duplex voice pipeline using Deepgram (STT) + Cartesia (TTS).

Replaces the Whisper+Piper local pipeline when LIVEKIT_ENABLED=true.

Architecture
────────────
  Microphone → Deepgram WebSocket (streaming STT) → Ice command queue
  Ice say()  → Cartesia REST API → sounddevice speakers

Key features over the old Whisper pipeline:
  • < 300ms STT latency  (vs 1-3 s Whisper)
  • < 100ms TTS latency  (vs 500ms Kokoro / 800ms Piper)
  • True full-duplex: user can interrupt the AI at any time
  • No GPU / local model required
"""

from __future__ import annotations

import io
import queue
import threading
import time
from typing import Any, Callable, Optional

from ice.speak import is_speaking as _is_speaking

import numpy as np
import sounddevice as sd
from loguru import logger

SAMPLE_RATE = 16_000
CHUNK_FRAMES = 4_000   # 250ms chunks sent to Deepgram
SILENCE_FRAME = bytes(3200)          # 1600 int16 samples = 100 ms @ 16 kHz
KEEPALIVE_INTERVAL_S = 5.0           # keepalive threshold in seconds

# ── Global interrupt flag ─────────────────────────────────────────────────────
# Set to True when user starts speaking so say() knows to stop playback.
_interrupt_event = threading.Event()


def interrupt_tts() -> None:
    """Signal that the user is speaking — stop any active TTS playback."""
    _interrupt_event.set()
    try:
        sd.stop()
    except Exception:
        pass
    try:
        from ice.speak import stop_speaking
        stop_speaking()
    except Exception:
        pass


def clear_interrupt() -> None:
    _interrupt_event.clear()


# ── Cartesia TTS ───────────────────────────────────────────────────────────────

# A warm, professional male voice from Cartesia's default library.
# You can swap this for any voice ID from your Cartesia dashboard.
_CARTESIA_VOICE_ID = "a0e99841-438c-4a64-b679-ae501e7d6091"  # British male
_CARTESIA_MODEL    = "sonic-2"
_CARTESIA_SR       = 22_050


def say_via_cartesia(text: str, api_key: str) -> bool:
    """
    Synthesise `text` using the Cartesia REST API and play it to speakers.

    Respects the global interrupt flag: if the user starts speaking mid-sentence,
    playback is stopped immediately.
    """
    if not text.strip():
        return False

    import httpx

    clear_interrupt()
    logger.debug(f"[Cartesia] Synthesising: '{text[:80]}{'…' if len(text) > 80 else ''}'")

    try:
        resp = httpx.post(
            "https://api.cartesia.ai/tts/bytes",
            headers={
                "X-API-Key": api_key,
                "Cartesia-Version": "2024-06-10",
                "Content-Type": "application/json",
            },
            json={
                "transcript": text,
                "model_id": _CARTESIA_MODEL,
                "voice": {"mode": "id", "id": _CARTESIA_VOICE_ID},
                "output_format": {
                    "container": "raw",
                    "encoding": "pcm_f32le",
                    "sample_rate": _CARTESIA_SR,
                },
            },
            timeout=15.0,
        )
        resp.raise_for_status()
    except Exception as exc:
        logger.error(f"[Cartesia] TTS request failed: {exc}")
        return False

    audio = np.frombuffer(resp.content, dtype=np.float32)
    if audio.size == 0:
        return False

    # Stream in 50ms chunks so we can check for interruption frequently
    chunk_size = int(_CARTESIA_SR * 0.05)
    pos = 0

    sd.stop()  # ensure nothing else is playing
    stream = sd.OutputStream(samplerate=_CARTESIA_SR, channels=1, dtype="float32")
    stream.start()

    try:
        while pos < len(audio):
            if _interrupt_event.is_set():
                logger.info("[Cartesia] Playback interrupted by user speech.")
                break
            end = min(pos + chunk_size, len(audio))
            stream.write(audio[pos:end])
            pos = end
    finally:
        stream.stop()
        stream.close()

    logger.debug("[Cartesia] Playback complete.")
    return True


# ── Deepgram streaming STT ─────────────────────────────────────────────────────

class DeepgramStreamer:
    """
    Streams microphone audio to Deepgram over WebSocket and emits
    final utterances via `on_utterance`.

    Interrupt behaviour: when a `is_final=True` transcript arrives
    while TTS is playing, we call interrupt_tts() before dispatching
    the utterance so Ice stops speaking immediately.
    """

    def __init__(
        self,
        api_key: str,
        on_utterance: Callable[[str], None],
        on_partial: Optional[Callable[[str], None]] = None,
        on_wake: Optional[Callable[[], None]] = None,
        require_wake_word: bool = False,
        wake_word: str = "jarvis",
    ) -> None:
        self._api_key = api_key
        self._on_utterance = on_utterance
        self._on_partial = on_partial
        self._on_wake = on_wake
        self._require_wake_word = require_wake_word
        self._wake_word = wake_word.lower()
        self._running = False
        self._thread: Optional[threading.Thread] = None
        self._sender_thread: Optional[threading.Thread] = None
        self._connection = None
        self._audio_q: queue.Queue[bytes] = queue.Queue(maxsize=256)
        self._awake = not require_wake_word  # start awake if no wake word required
        self._wake_detected_at: float = 0.0   # monotonic time when wake word was last detected
        self._wake_window_s: float = 8.0       # seconds to stay awake after wake word
        self._sentence_buffer: list[str] = []

    # ── Internal ──────────────────────────────────────────────────────────────

    def _on_message(self, *args, **kwargs) -> None:
        """Deepgram transcript callback."""
        # SDK v3 calls this with (live_client, result)
        result = None
        for arg in args:
            if hasattr(arg, "is_final"):
                result = arg
                break
        if result is None:
            result = kwargs.get("result")
        
        if result is None:
            return
            
        try:
            channel = result.channel
            alt = channel.alternatives[0]
            transcript = alt.transcript.strip()
            is_final = result.is_final
        except Exception as exc:
            logger.error(f"[Deepgram] Error parsing result: {exc}")
            return

        if not transcript:
            return

        # Partial result — show in UI
        if not is_final:
            self._on_partial(transcript)
            return

        # Final result
        logger.info(f"[Deepgram] Final Transcript: '{transcript}'")
        lower = transcript.lower()

        if self._require_wake_word:
            # --- Wake window timeout ---
            if self._awake and time.monotonic() - self._wake_detected_at > self._wake_window_s:
                logger.info("[Deepgram] Wake window expired — going back to sleep.")
                self._awake = False

            if not self._awake:
                # Check if wake word is present
                if self._wake_word in lower:
                    logger.info(f"[Deepgram] Wake word '{self._wake_word}' detected — listening for command…")
                    self._awake = True
                    self._wake_detected_at = time.monotonic()
                    
                    if self._on_wake:
                        try:
                            self._on_wake()
                        except Exception as e:
                            logger.error(f"[Deepgram] on_wake error: {e}")
                            
                    # Strip wake word and dispatch the rest if present on the same utterance
                    idx = lower.find(self._wake_word)
                    remainder = transcript[idx + len(self._wake_word):].strip()
                    import string as _string
                    clean_remainder = remainder.strip(_string.punctuation + " ")
                    if clean_remainder:
                        self._dispatch(clean_remainder)
                # No wake word → ignore
                return

        # Awake — dispatch the transcript
        self._dispatch(transcript)

    def _dispatch(self, text: str) -> None:
        """Interrupt any TTS in progress, then send utterance to Ice."""
        # If the AI is currently speaking, stop it immediately
        interrupt_tts()
        time.sleep(0.05)  # let the audio stream close cleanly
        clear_interrupt()

        logger.info(f"[Deepgram] Utterance → Ice: '{text}'")
        try:
            self._on_utterance(text)
        except Exception as exc:
            logger.error(f"[Deepgram] on_utterance callback error: {exc}")

        # After processing, reset the wake window so user must say wake word again
        if self._require_wake_word:
            self._awake = False
            self._wake_detected_at = 0.0

    def _on_error(self, *args, **kwargs) -> None:
        error = args[0] if args else kwargs.get("error", "unknown error")
        logger.error(f"[Deepgram] WebSocket error: {error}")

    def _on_close(self, *args, **kwargs) -> None:
        logger.info("[Deepgram] Connection closed.")

    def _audio_loop(self, current_conn: Optional[Any] = None) -> None:
        """Send queued PCM audio to Deepgram connection.

        TASK A — Acoustic Echo Mute Gate:
            When ICE TTS is active (`is_speaking()` is True) the live mic
            audio is replaced with SILENCE so Deepgram never transcribes
            ICE's own voice.

        TASK B — Keepalive Ping:
            If no real audio has been sent for >5 s, we inject one silent
            frame to prevent Deepgram 1011 WebSocket timeout disconnect.
        """
        if current_conn is None:
            current_conn = self._connection

        if current_conn is None:
            return

        _SILENCE_FRAME = SILENCE_FRAME
        _KEEPALIVE_S   = KEEPALIVE_INTERVAL_S
        last_real_audio_time = time.monotonic()

        while self._running and self._connection is current_conn:
            try:
                chunk = self._audio_q.get(timeout=0.2)
            except queue.Empty:
                # TASK B: inject keepalive silence if the connection is idle
                if not (self._running and self._connection is current_conn):
                    break
                if time.monotonic() - last_real_audio_time > _KEEPALIVE_S:
                    try:
                        current_conn.send(_SILENCE_FRAME)
                        logger.debug("[Deepgram] Keepalive silent frame sent.")
                    except Exception as exc:
                        logger.warning(f"[Deepgram] Keepalive send error: {exc}")
                        break
                    finally:
                        last_real_audio_time = time.monotonic()
                continue

            if not self._running or self._connection is not current_conn:
                if self._running and self._connection is not None:
                    try:
                        self._audio_q.put_nowait(chunk)
                    except queue.Full:
                        pass
                break

            # TASK A: mute mic during TTS playback
            if _is_speaking():
                logger.debug("[Deepgram] Mic muted during TTS.")
                payload = _SILENCE_FRAME
            else:
                payload = chunk

            try:
                current_conn.send(payload)
                last_real_audio_time = time.monotonic()
            except Exception as exc:
                logger.warning(f"[Deepgram] Audio send error: {exc}")
                break

    def _mic_callback(self, indata, frames, time_info, status) -> None:
        if status:
            logger.debug(f"[Deepgram] Mic status: {status}")
        pcm = (indata.flatten() * 32767).astype(np.int16)
        try:
            self._audio_q.put_nowait(pcm.tobytes())
        except queue.Full:
            pass

    def _connect_and_run(self) -> None:
        """Main thread: connect to Deepgram and stream mic audio. Auto-reconnects on drop."""
        try:
            from deepgram import DeepgramClient, LiveTranscriptionEvents, LiveOptions
        except ImportError:
            logger.error("[Deepgram] deepgram-sdk not installed. Run: pip install deepgram-sdk")
            return

        client = DeepgramClient(api_key=self._api_key)

        options = LiveOptions(
            model="nova-2",
            language="en",
            smart_format=True,
            punctuate=True,
            encoding="linear16",
            sample_rate=SAMPLE_RATE,
            channels=1,
            interim_results=True,
            endpointing=500,
            utterance_end_ms=1000,
        )

        retry_delay = 2.0   # seconds before first retry
        max_delay   = 30.0  # cap backoff at 30s

        while self._running:
            logger.info("[Deepgram] Connecting to streaming STT…")
            self._connection = None
            sender: Optional[threading.Thread] = None

            try:
                if hasattr(client.listen, "websocket"):
                    conn = client.listen.websocket.v("1")
                else:
                    conn = client.listen.live.v("1")
                conn.on(LiveTranscriptionEvents.Transcript, self._on_message)
                conn.on(LiveTranscriptionEvents.Error,      self._on_error)
                conn.on(LiveTranscriptionEvents.Close,      self._on_close)

                started = conn.start(options)
                if not started:
                    logger.error("[Deepgram] Failed to start connection — retrying in %ss…", retry_delay)
                    time.sleep(retry_delay)
                    retry_delay = min(retry_delay * 2, max_delay)
                    continue

                self._connection = conn
                retry_delay = 2.0   # reset backoff on successful connect
                logger.success("[Deepgram] Streaming STT connected.")
            except Exception as exc:
                logger.error(f"[Deepgram] Connection failed: {exc} — retrying in {retry_delay}s…")
                time.sleep(retry_delay)
                retry_delay = min(retry_delay * 2, max_delay)
                continue

            # Clear any stale audio chunks from previous connection before starting new sender
            while not self._audio_q.empty():
                try:
                    self._audio_q.get_nowait()
                except queue.Empty:
                    break

            # Start audio sender thread (new one per connection)
            sender = threading.Thread(
                target=self._audio_loop,
                args=(conn,),
                daemon=True,
                name="dg-audio-sender",
            )
            self._sender_thread = sender
            sender.start()

            # Open mic and keep streaming until connection closes or we are stopped
            stream_kwargs = dict(
                samplerate=SAMPLE_RATE,
                channels=1,
                dtype=np.float32,
                blocksize=CHUNK_FRAMES,
                callback=self._mic_callback,
            )
            try:
                with sd.InputStream(**stream_kwargs):
                    logger.info("[Deepgram] Microphone open — listening for speech…")
                    while self._running:
                        time.sleep(0.1)
                        # Detect if the connection died (keepalive timeout / server closed it / sender died)
                        try:
                            if self._connection and not self._connection.is_connected():
                                logger.warning("[Deepgram] Connection lost — reconnecting…")
                                break
                            if sender and not sender.is_alive():
                                logger.warning("[Deepgram] Audio sender thread exited — reconnecting…")
                                break
                        except Exception:
                            break
            except Exception as exc:
                logger.error(f"[Deepgram] Mic stream error: {exc}")
            finally:
                conn_to_finish = self._connection
                self._connection = None
                if sender and sender.is_alive():
                    sender.join(timeout=0.5)
                try:
                    if conn_to_finish:
                        conn_to_finish.finish()
                except Exception:
                    pass

            if self._running:
                logger.info(f"[Deepgram] Reconnecting in {retry_delay}s…")
                time.sleep(retry_delay)


    # ── Public API ────────────────────────────────────────────────────────────

    def start(self) -> None:
        if self._running:
            return
        self._running = True
        self._thread = threading.Thread(
            target=self._connect_and_run,
            daemon=True,
            name="ice-deepgram-streamer",
        )
        self._thread.start()
        logger.info("[Deepgram] Streamer started.")

    def stop(self) -> None:
        self._running = False
        conn_to_finish = self._connection
        self._connection = None
        if self._sender_thread and self._sender_thread.is_alive():
            self._sender_thread.join(timeout=1.0)
        try:
            if conn_to_finish:
                conn_to_finish.finish()
        except Exception:
            pass
        if self._thread:
            self._thread.join(timeout=3.0)
        logger.info("[Deepgram] Streamer stopped.")

    def set_awake(self, awake: bool = True) -> None:
        """Externally force the streamer into awake/listening state."""
        self._awake = awake


# ── Top-level helper ──────────────────────────────────────────────────────────

_streamer: Optional[DeepgramStreamer] = None


def start_full_duplex_voice(
    on_utterance: Callable[[str], None],
    on_partial: Optional[Callable[[str], None]] = None,
    on_wake: Optional[Callable[[], None]] = None,
) -> Optional[DeepgramStreamer]:
    """
    Start the Deepgram streaming STT.
    Returns the streamer instance (or None if keys are not configured).
    """
    global _streamer

    try:
        from ice.config import cfg
        api_key = cfg.livekit.deepgram_api_key
        require_wake = cfg.voice.require_wake_word
        wake_word = cfg.voice.wake_word
    except Exception as exc:
        logger.error(f"[FullDuplex] Config error: {exc}")
        return None

    if not api_key:
        logger.warning("[FullDuplex] DEEPGRAM_API_KEY not set. Falling back to Whisper.")
        return None

    _streamer = DeepgramStreamer(
        api_key=api_key,
        on_utterance=on_utterance,
        on_partial=on_partial,
        on_wake=on_wake,
        require_wake_word=require_wake,
        wake_word=wake_word,
    )
    _streamer.start()
    return _streamer


def stop_full_duplex_voice() -> None:
    global _streamer
    if _streamer:
        _streamer.stop()
        _streamer = None


def get_streamer() -> Optional[DeepgramStreamer]:
    return _streamer
