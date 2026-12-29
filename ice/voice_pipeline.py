"""
ice/voice_pipeline.py
─────────────────────
Advanced Voice Pipeline Orchestrator for Ice AI.

Pipeline stages:
  1. Microphone input via sounddevice (16 kHz mono)
  2. Acoustic Front-End: spectral noise suppression + AGC via noisereduce
  3. OpenWakeWord: local on-device wake-word detection (configurable, default: "jarvis")
  4. Silero VAD: neural voice activity detection (far-field robust)
  5. Streaming faster-whisper: real-time incremental transcription

All stages run 100% locally — zero cloud, zero API keys.
"""

from __future__ import annotations

import queue
import threading
import time
from typing import Callable, Optional

import numpy as np
import sounddevice as sd
from loguru import logger

SAMPLE_RATE = 16_000
CHANNELS = 1
CHUNK_FRAMES = 512   # ~32ms per chunk
DTYPE = np.float32

# Pipeline states
IDLE = "idle"
WAKE_PENDING = "wake"
CAPTURING = "capture"


# ── DeepFilterNet Wrapper ────────────────────────────────────────────────────────

_df_model = None
_df_state = None

def _load_deepfilternet() -> None:
    global _df_model, _df_state
    if _df_model is None:
        try:
            import torch
            from df.enhance import init_df
            logger.info("[VoicePipeline] Loading DeepFilterNet...")
            _df_model, _df_state, _ = init_df()
            logger.success("[VoicePipeline] DeepFilterNet loaded.")
        except Exception as exc:
            logger.warning(f"[VoicePipeline] DeepFilterNet unavailable ({exc}). Using noisereduce.")

_sb_model = None
def _load_speechbrain() -> None:
    global _sb_model
    if _sb_model is None:
        try:
            from speechbrain.inference.classifiers import EncoderClassifier
            logger.info("[VoicePipeline] Loading SpeechBrain Emotion model...")
            _sb_model = EncoderClassifier.from_hparams(source="speechbrain/emotion-recognition-wav2vec2-IEMOCAP", savedir="tmpdir")
            logger.success("[VoicePipeline] SpeechBrain Emotion model loaded.")
        except Exception as exc:
            logger.warning(f"[VoicePipeline] SpeechBrain unavailable ({exc}). Emotion detection disabled.")

def _denoise(audio: np.ndarray, sr: int = SAMPLE_RATE) -> np.ndarray:
    """Apply DeepFilterNet noise suppression, falling back to spectral subtraction."""
    global _df_model, _df_state
    try:
        from ice.config import cfg
        denoise_enabled = cfg.voice.denoise_enabled or cfg.voice.enhancement_enabled
    except Exception:
        denoise_enabled = False

    if not denoise_enabled:
        return audio.astype(np.float32)

    if _df_model is not None:
        try:
            import torch
            from df.enhance import enhance
            # df expects shape (1, frames)
            tensor = torch.from_numpy(audio).unsqueeze(0).float()
            enhanced = enhance(_df_model, _df_state, tensor)
            reduced = enhanced.squeeze(0).numpy()
            return reduced.astype(np.float32)
        except Exception as exc:
            logger.warning(f"[VoicePipeline] DeepFilterNet enhance failed ({exc}); falling back to noisereduce.")

    # Fallback: spectral noise suppression + soft AGC via noisereduce
    try:
        import noisereduce as nr
        reduced = nr.reduce_noise(y=audio, sr=sr, stationary=False, prop_decrease=0.85)
    except Exception:
        reduced = audio

    # Soft AGC: target RMS ≈ 0.05 (amplify quiet speech without clipping)
    rms = float(np.sqrt(np.mean(reduced ** 2)) + 1e-9)
    target = 0.05
    if rms < target:
        gain = min(target / rms, 6.0)  # cap at 6× gain
        reduced = np.clip(reduced * gain, -1.0, 1.0)
    return reduced.astype(np.float32)


# ── Silero VAD wrapper ────────────────────────────────────────────────────────

class SileroVAD:
    """Lightweight Silero VAD wrapper for per-chunk speech probability scoring."""

    _instance: Optional["SileroVAD"] = None

    def __init__(self) -> None:
        self._model = None
        self._utils = None
        self._loaded = False
        self._load()

    def _load(self) -> None:
        try:
            from ice.config import cfg
            if not cfg.voice.silero_enabled:
                logger.info("[VoicePipeline] Silero VAD disabled; using local energy VAD.")
                return
        except Exception:
            pass
        try:
            import torch
            model, utils = torch.hub.load(
                repo_or_dir="snakers4/silero-vad",
                model="silero_vad",
                force_reload=False,
                trust_repo=True,
                verbose=False,
            )
            self._model = model
            self._loaded = True
            logger.success("[VoicePipeline] Silero VAD loaded.")
        except Exception as exc:
            logger.warning(f"[VoicePipeline] Silero VAD unavailable ({exc}); using energy fallback.")

    def is_speech(self, audio_chunk: np.ndarray, threshold: float = 0.45) -> bool:
        """Return True if the chunk contains speech with confidence ≥ threshold."""
        if not self._loaded or self._model is None:
            # Energy fallback
            rms = float(np.sqrt(np.mean(audio_chunk ** 2)) * 32768)
            return rms > 20.0
        try:
            import torch
            tensor = torch.from_numpy(audio_chunk).float()
            if tensor.shape[0] not in (256, 512, 768, 1024):
                tensor = tensor[:512] if tensor.shape[0] > 512 else tensor
            prob = float(self._model(tensor, SAMPLE_RATE).item())
            return prob >= threshold
        except Exception as exc:
            logger.warning(f"[VoicePipeline] SileroVAD predict failed ({exc}); using energy fallback.")
            rms = float(np.sqrt(np.mean(audio_chunk ** 2)) * 32768)
            return rms > 20.0


# ── Wake-word detector ─────────────────────────────────────────────────────────

class WakeWordDetector:
    """
    openwakeword-based local wake-word detector.
    Falls back to a simple keyword search in the rolling Whisper transcript
    if openwakeword is unavailable (e.g., first-time install still downloading).
    """

    def __init__(self, wake_word: str = "jarvis", model_path: str | None = None) -> None:
        self._wake_word = wake_word.lower().strip()
        self._model_path = model_path
        self._model = None
        self._available = False
        self._prediction_keys: list[str] = []
        self._keys_logged = False
        # Load threshold and cooldown from config (with safe fallback defaults)
        try:
            from ice.config import cfg
            self._threshold: float = cfg.voice.wake_threshold
            self._cooldown_s: float = cfg.voice.wake_cooldown_s
        except Exception:
            self._threshold = 0.5
            self._cooldown_s = 1.5
        self._last_trigger_t: float = 0.0
        self._load()

    def _load(self) -> None:
        try:
            from openwakeword.model import Model
            from pathlib import Path
            from ice.config import cfg

            configured_path = self._model_path or str(cfg.voice.wake_model_path)
            model_path = Path(configured_path)

            if model_path.exists():
                logger.info(f"[VoicePipeline] Loading local wake word model: {model_path}")
                target = str(model_path)
            else:
                logger.info("[VoicePipeline] Using built-in 'hey_jarvis' model (local .onnx not found).")
                target = "hey_jarvis_v0.1"

            self._model = Model(
                wakeword_models=[target],
                enable_speex_noise_suppression=True,
            )
            self._available = True
            logger.success(
                f"[VoicePipeline] Wake word loaded: '{target}' "
                f"(threshold={self._threshold}, cooldown={self._cooldown_s}s)"
            )
        except Exception as exc:
            logger.warning(
                f"[VoicePipeline] Wake word model unavailable ({exc}). "
                "Falling back to transcript keyword search."
            )

    def detect(self, audio_chunk: np.ndarray) -> bool:
        """Return True if the configured wake-word is detected above threshold."""
        if not self._available or self._model is None:
            return False

        # Cooldown guard: ignore rapid re-triggers from the same utterance
        now = time.monotonic()
        if now - self._last_trigger_t < self._cooldown_s:
            return False

        try:
            chunk_int16 = (audio_chunk * 32768).astype(np.int16)
            prediction = self._model.predict(chunk_int16)

            # Log all available prediction keys once for debugging
            if not self._keys_logged and prediction:
                self._keys_logged = True
                logger.debug(f"[VoicePipeline] Wake model output keys: {list(prediction.keys())}")

            if not prediction:
                return False

            # Find best-scoring key and its score
            best_key = max(prediction, key=prediction.get)
            best_score = float(prediction[best_key])

            if best_score >= self._threshold:
                logger.debug(f"[VoicePipeline] Wake score: {best_key}={best_score:.3f} (threshold={self._threshold})")
                self._last_trigger_t = now
                return True
            return False
        except Exception as exc:
            logger.warning(f"[VoicePipeline] Wake word detection error: {exc}")
            return False

    @property
    def word(self) -> str:
        return self._wake_word


# ── Main pipeline ─────────────────────────────────────────────────────────────

class VoicePipeline:
    """
    Full voice pipeline: mic → AFE → VAD → (optional wake-word) → Whisper.

    Events:
        on_wake()             — called when wake-word is detected
        on_speech_start()     — called when VAD detects speech onset
        on_token(str)         — called with each incremental transcript token
        on_utterance(str)     — called with the final complete transcript
        on_silence()          — called when speech ends without result
    """

    def __init__(
        self,
        require_wake_word: bool = False,
        on_wake: Optional[Callable[[], None]] = None,
        on_speech_start: Optional[Callable[[], None]] = None,
        on_token: Optional[Callable[[str], None]] = None,
        on_utterance: Optional[Callable[[str], None]] = None,
        on_silence: Optional[Callable[[], None]] = None,
        on_amplitude: Optional[Callable[[float], None]] = None,
    ) -> None:
        self.require_wake_word = require_wake_word
        self.on_wake = on_wake or (lambda: None)
        self.on_speech_start = on_speech_start or (lambda: None)
        self.on_token = on_token or (lambda t: None)
        self.on_utterance = on_utterance or (lambda t: None)
        self.on_silence = on_silence or (lambda: None)
        self.on_amplitude = on_amplitude or (lambda a: None)

        self._vad = SileroVAD()
        try:
            from ice.config import cfg
            self._wake = WakeWordDetector(cfg.voice.wake_word, str(cfg.voice.wake_model_path))
        except Exception:
            self._wake = WakeWordDetector()
        self._whisper = None
        self._audio_q: queue.Queue[np.ndarray] = queue.Queue(maxsize=256)
        self._transcribe_q: queue.Queue[tuple[str, np.ndarray] | None] = queue.Queue()
        self._transcribe_thread: Optional[threading.Thread] = None
        self._running = False
        self._thread: Optional[threading.Thread] = None
        self._manual_wake = threading.Event()
        self._input_device: Optional[int | str] = None
        self._detect_input_device()

    def _detect_input_device(self) -> None:
        try:
            from ice.config import cfg
            configured = cfg.voice.input_device.strip()
            if configured:
                self._input_device = configured
                return
        except Exception:
            pass
        try:
            devices = sd.query_devices()
            for i, d in enumerate(devices):
                if d.get("max_input_channels", 0) > 0:
                    self._input_device = i
                    logger.info(f"[VoicePipeline] Mic: {d.get('name', i)}")
                    break
        except Exception as exc:
            logger.warning(f"[VoicePipeline] Could not detect mic: {exc}")

    def _load_whisper(self) -> None:
        if self._whisper is not None:
            return
        try:
            from ice.config import cfg
            from faster_whisper import WhisperModel
            self._whisper = WhisperModel(
                cfg.whisper.model_size,
                device=cfg.whisper.device,
                compute_type=cfg.whisper.compute_type,
            )
            logger.success("[VoicePipeline] Whisper model loaded.")
        except Exception as exc:
            logger.error(f"[VoicePipeline] Whisper failed to load: {exc}")

    def _transcribe(self, audio: np.ndarray) -> str:
        if self._whisper is None:
            return ""
        t0 = time.monotonic()
        audio_s = len(audio) / float(SAMPLE_RATE)
        try:
            segments, _ = self._whisper.transcribe(
                audio,
                beam_size=3,
                best_of=3,
                temperature=0.0,
                language="en",
                vad_filter=True,
                vad_parameters={"min_silence_duration_ms": 300, "speech_pad_ms": 80},
                word_timestamps=False,
                condition_on_previous_text=False,
            )
            tokens: list[str] = []
            for seg in segments:
                token = seg.text.strip()
                if token:
                    tokens.append(token)
                    # Send the cumulative partial so the UI can replace it
                    # without duplicating words on every segment.
                    self.on_token(" ".join(tokens))
            result = " ".join(tokens).strip().lower()
            elapsed_ms = (time.monotonic() - t0) * 1000.0
            logger.info(f"[VoicePipeline] _transcribe took {elapsed_ms:.1f}ms for {audio_s:.2f}s audio")
            return result
        except Exception as exc:
            elapsed_ms = (time.monotonic() - t0) * 1000.0
            logger.warning(f"[VoicePipeline] Transcription error after {elapsed_ms:.1f}ms: {exc}")
            return ""

    def _start_transcribe_worker(self) -> None:
        if self._transcribe_thread is not None and self._transcribe_thread.is_alive():
            return
        self._transcribe_thread = threading.Thread(
            target=self._transcribe_worker_loop,
            daemon=True,
            name="ice-voice-transcribe",
        )
        self._transcribe_thread.start()

    def _enqueue_transcription(self, kind: str, audio: np.ndarray) -> None:
        """Queue audio for the single FIFO transcription worker thread."""
        self._start_transcribe_worker()
        self._transcribe_q.put((kind, audio))

    def _handle_transcription_item(self, kind: str, audio: np.ndarray) -> None:
        text = self._transcribe(audio)
        if kind == "wake":
            clean_text = "".join(c for c in text.lower() if c.isalnum() or c.isspace())
            wake_word = self._wake.word.replace(" ", "")
            wake_aliases = {wake_word}
            if wake_word == "jarvis":
                wake_aliases.update({"javis", "jarvisai"})
            if any(alias in clean_text.replace(" ", "") for alias in wake_aliases):
                logger.info(f"[VoicePipeline] Fallback Wake word detected in: '{text}'")
                self.on_wake()
                self._pipeline_state = WAKE_PENDING
            return

        _t_clean = text.lower().replace(",", "").replace(".", "").replace("'", "").strip()
        if _t_clean in ("thank you", "im sorry", "you") or "im sorry im sorry" in _t_clean:
            text = ""
        if text.strip():
            emotion = "neutral"
            if _sb_model is not None:
                try:
                    import torch
                    tensor = torch.from_numpy(audio).unsqueeze(0).float()
                    out_prob, score, index, text_lab = _sb_model.classify_batch(tensor)
                    emotion = text_lab[0]
                    logger.info(f"[VoicePipeline] Detected emotion: {emotion}")
                except Exception:
                    pass
            text_with_emotion = (
                f"[{emotion}] {text}"
                if _sb_model is not None else text
            )
            logger.info(f"[VoicePipeline] Utterance: '{text_with_emotion}'")
            self.on_utterance(text_with_emotion)
        else:
            self.on_silence()

    def _transcribe_worker_loop(self) -> None:
        while True:
            item = self._transcribe_q.get()
            if item is None:
                self._transcribe_q.task_done()
                break
            kind, audio = item
            try:
                self._handle_transcription_item(kind, audio)
            except Exception as exc:
                logger.error(f"[VoicePipeline] Transcription worker error: {exc}")
            finally:
                self._transcribe_q.task_done()

    def _audio_callback(self, indata, frames, time_info, status) -> None:
        try:
            if status:
                logger.debug(f"[VoicePipeline] Audio status: {status}")

            # ── TTS Echo & Barge-In Guard (Moshi Duplex Hardening) ───────────
            speaking = False
            try:
                from ice.tts_guard import is_speaking
                speaking = is_speaking()
            except Exception:
                speaking = False

            chunk = indata.copy().flatten().astype(DTYPE)
            amp = float(np.abs(chunk).mean())

            if speaking:
                # While TTS is speaking, inspect chunk for user barge-in before discarding
                barge_in = False
                try:
                    # Check wake-word model
                    if hasattr(self, "_wake") and self._wake._available and self._wake.detect(chunk):
                        barge_in = True
                    elif amp > 0.12 and hasattr(self, "_vad") and self._vad.is_speech(chunk):
                        self._barge_in_streak = getattr(self, "_barge_in_streak", 0) + 1
                        if self._barge_in_streak >= 3:  # ~96ms of sustained high-energy speech
                            barge_in = True
                    else:
                        self._barge_in_streak = 0
                except Exception as b_err:
                    logger.debug(f"[VoicePipeline] Barge-in evaluation error: {b_err}")
                    self._barge_in_streak = 0

                if barge_in:
                    logger.info("[VoicePipeline] 🛑 Voice barge-in detected! Interrupted agent speech.")
                    try:
                        from ice.speak import interrupt_speech
                        from ice.tts_guard import reset_speaking
                        interrupt_speech()
                        reset_speaking()
                    except Exception as int_err:
                        logger.debug(f"[VoicePipeline] Failed to trigger interrupt: {int_err}")

                    self._barge_in_streak = 0
                    self._drain_audio_queue()
                    self.on_wake()
                    self.on_speech_start()
                    self._pipeline_state = CAPTURING
                    # Let barge-in audio chunk proceed to queue
                else:
                    # Suppress speaker echo from triggering false wake words
                    try:
                        self.on_amplitude(min(amp * 20, 1.0))
                    except Exception:
                        pass
                    return

            try:
                self._audio_q.put_nowait(chunk)
            except queue.Full:
                logger.warning("[VoicePipeline] Audio queue full; dropping old frame under load.")
                try:
                    self._audio_q.get_nowait()
                    self._audio_q.put_nowait(chunk)
                except (queue.Empty, queue.Full):
                    pass

            # Report amplitude for waveform display
            try:
                self.on_amplitude(min(amp * 20, 1.0))
            except Exception:
                pass
        except Exception as fatal_cb_err:
            logger.error(f"[VoicePipeline] Unhandled exception in audio callback: {fatal_cb_err}")


    def _drain_audio_queue(self) -> None:
        """Discard audio captured while Whisper was transcribing the last turn."""
        while True:
            try:
                self._audio_q.get_nowait()
            except queue.Empty:
                return

    def _run_loop(self) -> None:
        """Background pipeline loop: wakeword → VAD → transcribe."""
        self._load_whisper()
        try:
            from ice.config import cfg
            if cfg.voice.enhancement_enabled:
                _load_deepfilternet()
            if cfg.voice.emotion_enabled:
                _load_speechbrain()
        except Exception as exc:
            logger.debug(f"[VoicePipeline] Optional voice enhancements skipped: {exc}")

        stream_kwargs: dict = {
            "samplerate": SAMPLE_RATE,
            "channels": CHANNELS,
            "dtype": DTYPE,
            "blocksize": CHUNK_FRAMES,
            "callback": self._audio_callback,
        }
        if self._input_device is not None:
            stream_kwargs["device"] = self._input_device

        logger.info("[VoicePipeline] Listening loop started.")

        # State
        IDLE, WAKE_PENDING, CAPTURING = "idle", "wake", "capture"
        self._pipeline_state = IDLE if self.require_wake_word else WAKE_PENDING
        if self._manual_wake.is_set():
            self._pipeline_state = WAKE_PENDING
            self._manual_wake.clear()
        speech_chunks: list[np.ndarray] = []
        silent_streak = 0
        SILENT_END = 14   # ~448ms of silence to end utterance without cutting words
        SPEECH_MIN = 4    # minimum speech chunks to count as an utterance
        
        fallback_speech_chunks: list[np.ndarray] = []
        fallback_silent_streak = 0

        with sd.InputStream(**stream_kwargs):
            while self._running:
                try:
                    chunk = self._audio_q.get(timeout=0.1)
                except queue.Empty:
                    continue

                try:
                    # Denoise
                    chunk_clean = _denoise(chunk)
                    is_speech = self._vad.is_speech(chunk_clean)

                    if self._pipeline_state == IDLE:
                        if self._wake._available:
                            # Wake word mode — check every chunk with openwakeword
                            if self._wake.detect(chunk_clean):
                                logger.info("[VoicePipeline] Wake word detected!")
                                self.on_wake()
                                if is_speech:
                                    self.on_speech_start()
                                    self._pipeline_state = CAPTURING
                                    speech_chunks = [chunk_clean]
                                    silent_streak = 0
                                else:
                                    self._pipeline_state = WAKE_PENDING
                                    speech_chunks = []
                                    silent_streak = 0
                        else:
                            # Fallback: transcribe chunks and search for wake word
                            if is_speech:
                                fallback_speech_chunks.append(chunk_clean)
                                fallback_silent_streak = 0
                            else:
                                if fallback_speech_chunks:
                                    fallback_speech_chunks.append(chunk_clean)
                                    fallback_silent_streak += 1
                                    if fallback_silent_streak >= SILENT_END:
                                        if len(fallback_speech_chunks) >= SPEECH_MIN:
                                            audio = np.concatenate(fallback_speech_chunks)
                                            self._enqueue_transcription("wake", audio)
                                        fallback_speech_chunks = []
                                        fallback_silent_streak = 0

                    elif self._pipeline_state == WAKE_PENDING:
                        # Waiting for speech to start after wake word (or in no-wake-word mode)
                        if is_speech:
                            self.on_speech_start()
                            self._pipeline_state = CAPTURING
                            speech_chunks = [chunk_clean]
                            silent_streak = 0

                    elif self._pipeline_state == CAPTURING:
                        if is_speech:
                            speech_chunks.append(chunk_clean)
                            silent_streak = 0
                        else:
                            speech_chunks.append(chunk_clean)
                            silent_streak += 1
                            if silent_streak >= SILENT_END:
                                # End of utterance
                                if len(speech_chunks) >= SPEECH_MIN:
                                    audio = np.concatenate(speech_chunks)
                                    self._enqueue_transcription("utterance", audio)
                                else:
                                    self.on_silence()
                                speech_chunks = []
                                silent_streak = 0
                                self._pipeline_state = IDLE if self.require_wake_word else WAKE_PENDING
                except Exception as loop_err:
                    logger.error(f"[VoicePipeline] Error in background listening loop: {loop_err}")
                    time.sleep(0.05)

        logger.info("[VoicePipeline] Listening loop stopped.")

    def trigger_wake(self) -> None:
        """Manually trigger the wake state (e.g. mic button pressed)."""
        self._manual_wake.set()
        if hasattr(self, "_pipeline_state"):
            self._pipeline_state = "wake"

    def start(self) -> None:
        """Start the background pipeline thread."""
        if self._running:
            return
        self._running = True
        self._start_transcribe_worker()
        self._thread = threading.Thread(
            target=self._run_loop, daemon=True, name="ice-voice-pipeline"
        )
        self._thread.start()
        logger.info("[VoicePipeline] Started.")

    def stop(self) -> None:
        """Stop the background pipeline."""
        self._running = False
        if self._transcribe_thread and self._transcribe_thread.is_alive():
            self._transcribe_q.put(None)
            self._transcribe_thread.join(timeout=2.0)
        if self._thread:
            self._thread.join(timeout=2.0)
        logger.info("[VoicePipeline] Stopped.")

    def listen_once(self, timeout: float = 15.0, abort_check: Optional[Callable[[], bool]] = None) -> str:
        """
        Compatibility shim: block until one utterance is captured, then return transcript.
        Used by code that previously called Listener.listen().
        """
        result: list[str] = []
        done = threading.Event()

        def _on_utterance(text: str) -> None:
            result.append(text)
            done.set()

        old_cb = self.on_utterance
        self.on_utterance = _on_utterance
        try:
            deadline = time.monotonic() + timeout
            while not done.is_set():
                if abort_check and abort_check():
                    break
                if time.monotonic() > deadline:
                    raise TimeoutError("VoicePipeline: no utterance within timeout.")
                time.sleep(0.05)
            return result[0] if result else ""
        finally:
            self.on_utterance = old_cb


# ── Singleton ─────────────────────────────────────────────────────────────────

_pipeline: Optional[VoicePipeline] = None


def get_pipeline() -> VoicePipeline:
    global _pipeline
    if _pipeline is None:
        _pipeline = VoicePipeline()
    return _pipeline
