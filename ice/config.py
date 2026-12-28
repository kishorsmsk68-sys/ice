"""
ice/config.py
─────────────
Central configuration loader for Ice AI.
Reads from .env file and provides typed, validated settings to all modules.
"""

from __future__ import annotations

import os
from dataclasses import dataclass, field
from pathlib import Path

from dotenv import load_dotenv

# Load .env from project root (two levels up from this file)
_ROOT = Path(__file__).resolve().parent.parent
load_dotenv(_ROOT / ".env")


def _get(key: str, default: str = "") -> str:
    return os.environ.get(key, default)


def _get_int(key: str, default: int = 0) -> int:
    try:
        return int(os.environ.get(key, default))
    except (ValueError, TypeError):
        return default


def _get_float(key: str, default: float = 0.0) -> float:
    try:
        return float(os.environ.get(key, default))
    except (ValueError, TypeError):
        return default


def _get_bool(key: str, default: bool = False) -> bool:
    value = os.environ.get(key)
    if value is None:
        return default
    return value.strip().lower() in {"1", "true", "yes", "on"}


def _get_path(key: str, default: str) -> Path:
    path = Path(_get(key, default))
    return path if path.is_absolute() else _ROOT / path


# ── Groq ─────────────────────────────────────────────────────────────────────

@dataclass(frozen=True)
class GroqConfig:
    api_key: str = field(default_factory=lambda: _get("GROQ_API_KEY"))
    model: str = field(default_factory=lambda: _get("GROQ_MODEL", "llama-3.3-70b-versatile"))

    def validate(self) -> None:
        if not self.api_key or self.api_key == "your_groq_api_key_here":
            raise EnvironmentError(
                "GROQ_API_KEY is not set. Add it to your .env file."
            )


# ── OpenRouter ────────────────────────────────────────────────────────────────

@dataclass(frozen=True)
class OpenRouterConfig:
    api_key: str = field(default_factory=lambda: _get("OPENROUTER_API_KEY"))
    model: str = field(default_factory=lambda: _get("OPENROUTER_MODEL", "qwen/qwen2.5-vl-72b-instruct"))
    base_url: str = "https://openrouter.ai/api/v1"

    def validate(self) -> None:
        if not self.api_key or self.api_key == "your_openrouter_api_key_here":
            raise EnvironmentError(
                "OPENROUTER_API_KEY is not set. Add it to your .env file."
            )


# ── Google Gemini ─────────────────────────────────────────────────────────────

@dataclass(frozen=True)
class GeminiConfig:
    api_key: str = field(default_factory=lambda: _get("GEMINI_API_KEY", _get("GOOGLE_API_KEY")))
    model: str = field(default_factory=lambda: _get("GEMINI_MODEL", "gemini-2.0-flash"))
    base_url: str = "https://generativelanguage.googleapis.com/v1beta"

    @property
    def is_configured(self) -> bool:
        return bool(self.api_key and self.api_key != "your_gemini_api_key_here")


# ── NVIDIA NIM ────────────────────────────────────────────────────────────────

@dataclass(frozen=True)
class NvidiaConfig:
    api_key: str = field(default_factory=lambda: _get("NVIDIA_API_KEY"))
    model: str = field(default_factory=lambda: _get("NVIDIA_MODEL", "meta/llama-3.2-90b-vision-instruct"))
    base_url: str = "https://integrate.api.nvidia.com/v1"

    @property
    def is_configured(self) -> bool:
        return bool(self.api_key and self.api_key.startswith("nvapi-"))


# ── Whisper / STT ─────────────────────────────────────────────────────────────

@dataclass(frozen=True)
class WhisperConfig:
    model_size: str = field(default_factory=lambda: _get("WHISPER_MODEL_SIZE", "tiny.en"))
    device: str = field(default_factory=lambda: _get("WHISPER_DEVICE", "cpu"))
    compute_type: str = field(default_factory=lambda: _get("WHISPER_COMPUTE_TYPE", "int8"))


# ── VAD ───────────────────────────────────────────────────────────────────────

@dataclass(frozen=True)
class VADConfig:
    silence_threshold_s: float = field(
        default_factory=lambda: _get_float("VAD_SILENCE_THRESHOLD_S", 1.2)
    )
    energy_threshold: float = field(
        default_factory=lambda: _get_float("VAD_ENERGY_THRESHOLD", 300.0)
    )


# ── Piper TTS ─────────────────────────────────────────────────────────────────

@dataclass(frozen=True)
class PiperConfig:
    model_path: Path = field(
        default_factory=lambda: _get_path("PIPER_MODEL_PATH", "models/en_US-lessac-medium.onnx")
    )
    config_path: Path = field(
        default_factory=lambda: _get_path("PIPER_CONFIG_PATH", "models/en_US-lessac-medium.onnx.json")
    )
    voice: str = field(default_factory=lambda: _get("TTS_VOICE", "am_michael"))
    adaptive: bool = field(default_factory=lambda: _get_bool("TTS_ADAPTIVE", True))
    base_speed: float = field(default_factory=lambda: _get_float("TTS_BASE_SPEED", 0.98))


@dataclass(frozen=True)
class GestureConfig:
    """Optional concurrent camera gesture control settings."""
    enabled: bool = field(default_factory=lambda: _get_bool("GESTURE_ENABLED", True))
    camera_index: int = field(default_factory=lambda: _get_int("GESTURE_CAMERA_INDEX", 0))
    max_hands: int = field(default_factory=lambda: _get_int("GESTURE_MAX_HANDS", 2))
    confidence: float = field(default_factory=lambda: _get_float("GESTURE_CONFIDENCE", 0.65))
    max_fps: float = field(default_factory=lambda: _get_float("GESTURE_MAX_FPS", 15.0))
    # middle_drag is the normal Blender/CAD orbit action.  Other supported
    # mappings are right_drag, shift_middle_drag, ctrl_middle_drag, and
    # alt_middle_drag.
    orbit_action: str = field(default_factory=lambda: _get("GESTURE_ORBIT_ACTION", "middle_drag"))
    model_path: Path = field(
        default_factory=lambda: _get_path("GESTURE_MODEL_PATH", "models/hand_landmarker.task")
    )


@dataclass(frozen=True)
class ObjectDetectionConfig:
    """Lightweight camera object detection sharing the gesture camera."""
    enabled: bool = field(default_factory=lambda: _get_bool("OBJECT_DETECTION_ENABLED", True))
    model_path: Path = field(
        default_factory=lambda: _get_path("OBJECT_DETECTION_MODEL_PATH", "models/efficientdet_lite0.tflite")
    )
    score_threshold: float = field(
        default_factory=lambda: _get_float("OBJECT_DETECTION_SCORE_THRESHOLD", 0.45)
    )
    max_results: int = field(default_factory=lambda: _get_int("OBJECT_DETECTION_MAX_RESULTS", 6))
    interval_s: float = field(default_factory=lambda: _get_float("OBJECT_DETECTION_INTERVAL_S", 2.0))


@dataclass(frozen=True)
class LocalFilesConfig:
    """Deterministic local-files root used by the evaluation and file skill."""

    enabled: bool = field(default_factory=lambda: _get_bool("LOCAL_FILES_ENABLED", True))
    scratch_dir: Path = field(
        default_factory=lambda: _get_path("ICE_SCRATCH_DIR", "data/evaluation_scratch")
    )


@dataclass(frozen=True)
class VoiceConfig:
    """Configuration for continuous voice activation and conversational mode."""
    enabled: bool = field(default_factory=lambda: _get_bool("VOICE_ENABLED", True))
    wake_word: str = field(default_factory=lambda: _get("VOICE_WAKE_WORD", "jarvis"))
    wake_model_path: Path = field(
        default_factory=lambda: _get_path("VOICE_WAKE_MODEL_PATH", "jarvis.onnx")
    )
    # Minimum confidence score (0.0–1.0) for wake-word to trigger.
    # Higher = fewer false positives; lower = more sensitive.
    # Override with WAKE_THRESHOLD env var.
    wake_threshold: float = field(default_factory=lambda: _get_float("WAKE_THRESHOLD", 0.5))
    # Seconds to wait before the wake word can fire again (debounce).
    # Prevents a single utterance from triggering multiple times.
    # Override with WAKE_COOLDOWN_S env var.
    wake_cooldown_s: float = field(default_factory=lambda: _get_float("WAKE_COOLDOWN_S", 1.5))
    require_wake_word: bool = field(default_factory=lambda: _get_bool("VOICE_REQUIRE_WAKE_WORD", True))
    session_timeout_s: float = field(default_factory=lambda: _get_float("VOICE_SESSION_TIMEOUT_S", 300.0))
    listen_timeout_s: float = field(default_factory=lambda: _get_float("VOICE_LISTEN_TIMEOUT_S", 300.0))
    input_device: str = field(default_factory=lambda: _get("AUDIO_INPUT_DEVICE", ""))
    enhancement_enabled: bool = field(default_factory=lambda: _get_bool("VOICE_ENHANCEMENT_ENABLED", False))
    denoise_enabled: bool = field(default_factory=lambda: _get_bool("VOICE_DENOISE_ENABLED", False))
    emotion_enabled: bool = field(default_factory=lambda: _get_bool("VOICE_EMOTION_ENABLED", False))
    silero_enabled: bool = field(default_factory=lambda: _get_bool("VOICE_SILERO_ENABLED", False))


@dataclass(frozen=True)
class LiveKitConfig:
    enabled: bool = field(default_factory=lambda: _get_bool("LIVEKIT_ENABLED", False))
    url: str = field(default_factory=lambda: _get("LIVEKIT_URL", ""))
    api_key: str = field(default_factory=lambda: _get("LIVEKIT_API_KEY", ""))
    api_secret: str = field(default_factory=lambda: _get("LIVEKIT_API_SECRET", ""))
    deepgram_api_key: str = field(default_factory=lambda: _get("DEEPGRAM_API_KEY", ""))
    cartesia_api_key: str = field(default_factory=lambda: _get("CARTESIA_API_KEY", ""))


@dataclass(frozen=True)
class OfflineReasoningConfig:
    """No-network fallback for deterministic, low-risk actions."""

    enabled: bool = field(default_factory=lambda: _get_bool("OFFLINE_REASONING_ENABLED", True))


# ── Agent ─────────────────────────────────────────────────────────────────────

@dataclass(frozen=True)
class AgentConfig:
    max_steps: int = field(default_factory=lambda: _get_int("AGENT_MAX_STEPS", 20))
    hotkey_push_to_talk: str = field(
        default_factory=lambda: _get("HOTKEY_PUSH_TO_TALK", "ctrl+space")
    )
    hotkey_abort: str = field(default_factory=lambda: _get("HOTKEY_ABORT", "ctrl+shift+q"))
    capture_monitor: int = field(default_factory=lambda: _get_int("CAPTURE_MONITOR", 1))
    monitor_fps: float = field(default_factory=lambda: _get_float("SCREEN_MONITOR_FPS", 0.25))
    dashboard_enabled: bool = field(default_factory=lambda: _get_bool("DASHBOARD_ENABLED", False))


@dataclass(frozen=True)
class VisionNetConfig:
    """Bounded, opt-in configuration for the learned UI refinement network."""
    enabled: bool = field(default_factory=lambda: _get_bool("VISION_NET_ENABLED", True))
    checkpoint_path: Path = field(
        default_factory=lambda: _get_path("VISION_NET_CHECKPOINT", "models/vision_net.pt")
    )
    max_elements: int = field(default_factory=lambda: _get_int("VISION_NET_MAX_ELEMENTS", 8))
    max_latency_ms: int = field(default_factory=lambda: _get_int("VISION_NET_MAX_LATENCY_MS", 500))
    use_dual_encoder: bool = field(
        default_factory=lambda: _get_bool("VISION_NET_USE_DUAL_ENCODER", False)
    )
    allow_remote_models: bool = field(
        default_factory=lambda: _get_bool("VISION_NET_ALLOW_REMOTE_MODELS", False)
    )


# ── REA Reverse Engineering ──────────────────────────────────────────────────

@dataclass(frozen=True)
class REAConfig:
    enabled: bool = field(default_factory=lambda: _get_bool("REA_ENABLED", True))
    command: str = field(default_factory=lambda: _get("REA_COMMAND", "npx -y rea-agents"))
    timeout_s: float = field(default_factory=lambda: _get_float("REA_TIMEOUT_S", 60.0))


# ── Root Config ───────────────────────────────────────────────────────────────

@dataclass(frozen=True)
class ProductionConfig:
    """Bounded, fail-closed runtime controls for production deployments."""

    environment: str = field(default_factory=lambda: _get("ICE_ENV", "development").strip().lower())
    log_level: str = field(default_factory=lambda: _get("ICE_LOG_LEVEL", "INFO"))
    max_command_chars: int = field(default_factory=lambda: _get_int("ICE_MAX_COMMAND_CHARS", 2000))
    task_timeout_s: float = field(default_factory=lambda: _get_float("ICE_TASK_TIMEOUT_S", 300.0))
    recovery_max_strategies: int = field(default_factory=lambda: _get_int("ICE_RECOVERY_MAX_STRATEGIES", 6))
    recovery_timeout_s: float = field(default_factory=lambda: _get_float("ICE_RECOVERY_TIMEOUT_S", 45.0))
    mcp_read_retries: int = field(default_factory=lambda: _get_int("ICE_MCP_READ_RETRIES", 2))
    mcp_retry_delay_s: float = field(default_factory=lambda: _get_float("ICE_MCP_RETRY_DELAY_S", 0.5))
    audit_max_value_chars: int = field(default_factory=lambda: _get_int("ICE_AUDIT_MAX_VALUE_CHARS", 500))
    provider_failure_threshold: int = field(
        default_factory=lambda: _get_int("ICE_PROVIDER_FAILURE_THRESHOLD", 3)
    )
    provider_cooldown_s: float = field(
        default_factory=lambda: _get_float("ICE_PROVIDER_COOLDOWN_S", 60.0)
    )

    @property
    def is_production(self) -> bool:
        return self.environment == "production"

    def validate(self) -> None:
        if self.environment not in {"development", "staging", "production"}:
            raise EnvironmentError("ICE_ENV must be development, staging, or production.")
        if self.max_command_chars < 128:
            raise EnvironmentError("ICE_MAX_COMMAND_CHARS must be at least 128.")
        if self.task_timeout_s <= 0:
            raise EnvironmentError("ICE_TASK_TIMEOUT_S must be greater than zero.")
        if not 1 <= self.recovery_max_strategies <= 9:
            raise EnvironmentError("ICE_RECOVERY_MAX_STRATEGIES must be between 1 and 9.")
        if self.recovery_timeout_s <= 0:
            raise EnvironmentError("ICE_RECOVERY_TIMEOUT_S must be greater than zero.")
        if not 0 <= self.mcp_read_retries <= 5:
            raise EnvironmentError("ICE_MCP_READ_RETRIES must be between 0 and 5.")
        if self.mcp_retry_delay_s < 0:
            raise EnvironmentError("ICE_MCP_RETRY_DELAY_S cannot be negative.")
        if self.provider_failure_threshold < 1:
            raise EnvironmentError("ICE_PROVIDER_FAILURE_THRESHOLD must be at least 1.")
        if self.provider_cooldown_s < 0:
            raise EnvironmentError("ICE_PROVIDER_COOLDOWN_S cannot be negative.")


@dataclass(frozen=True)
class Config:
    groq: GroqConfig = field(default_factory=GroqConfig)
    openrouter: OpenRouterConfig = field(default_factory=OpenRouterConfig)
    gemini: GeminiConfig = field(default_factory=GeminiConfig)
    nvidia: NvidiaConfig = field(default_factory=NvidiaConfig)
    whisper: WhisperConfig = field(default_factory=WhisperConfig)
    vad: VADConfig = field(default_factory=VADConfig)
    piper: PiperConfig = field(default_factory=PiperConfig)
    gesture: GestureConfig = field(default_factory=GestureConfig)
    object_detection: ObjectDetectionConfig = field(default_factory=ObjectDetectionConfig)
    local_files: LocalFilesConfig = field(default_factory=LocalFilesConfig)
    voice: VoiceConfig = field(default_factory=VoiceConfig)
    livekit: LiveKitConfig = field(default_factory=LiveKitConfig)
    offline_reasoning: OfflineReasoningConfig = field(default_factory=OfflineReasoningConfig)
    agent: AgentConfig = field(default_factory=AgentConfig)

    vision_net: VisionNetConfig = field(default_factory=VisionNetConfig)
    rea: REAConfig = field(default_factory=REAConfig)
    production: ProductionConfig = field(default_factory=ProductionConfig)
    root_dir: Path = _ROOT
    models_dir: Path = _ROOT / "models"
    logs_dir: Path = _ROOT / "logs"
    data_dir: Path = _ROOT / "data"

    def validate(self) -> None:
        """Raise early with a clear message if required config is missing."""
        # Remote providers are optional when the deterministic offline tier is
        # enabled. This keeps ICE partially usable during outages or setup.
        if not self.offline_reasoning.enabled:
            self.groq.validate()
            self.openrouter.validate()
        self.production.validate()


# Singleton — import this everywhere
cfg = Config()
