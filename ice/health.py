"""
ice/health.py
─────────────
Runtime health diagnostics for Ice AI.

Checks every loaded component and API connection, then returns a structured
status report. This is surfaced via the '/status' command in the floating UI.
"""

from __future__ import annotations
from dataclasses import dataclass, field
from pathlib import Path

from loguru import logger


@dataclass
class ComponentStatus:
    name: str
    ok: bool
    detail: str
    emoji: str = field(init=False)

    def __post_init__(self) -> None:
        self.emoji = "✅" if self.ok else "❌"

    def __str__(self) -> str:
        return f"{self.emoji} {self.name}: {self.detail}"


def _check_wake_word() -> ComponentStatus:
    try:
        from ice.config import cfg
        model_path = cfg.voice.wake_model_path
        if Path(str(model_path)).exists():
            return ComponentStatus("Wake Word", True, f"Local: {Path(str(model_path)).name}")
        return ComponentStatus("Wake Word", True, "Built-in hey_jarvis_v0.1")
    except Exception as e:
        return ComponentStatus("Wake Word", False, str(e))


def _check_whisper() -> ComponentStatus:
    try:
        from ice.config import cfg
        try:
            import faster_whisper  # noqa: F401
            return ComponentStatus("Whisper STT", True, f"{cfg.whisper.model_size} / {cfg.whisper.compute_type}")
        except ImportError:
            return ComponentStatus("Whisper STT", False, "faster-whisper not installed")
    except Exception as e:
        return ComponentStatus("Whisper STT", False, str(e))


def _check_omniparser() -> ComponentStatus:
    try:
        from ice.config import cfg
        onnx = cfg.models_dir / "omniparser_yolo_int8.onnx"
        pt = cfg.models_dir / "omniparser_yolo.pt"
        if onnx.exists():
            mb = onnx.stat().st_size / 1_000_000
            return ComponentStatus("OmniParser YOLO", True, f"ONNX INT8 ({mb:.1f} MB)")
        if pt.exists():
            mb = pt.stat().st_size / 1_000_000
            return ComponentStatus("OmniParser YOLO", True, f"PyTorch ({mb:.1f} MB)")
        return ComponentStatus("OmniParser YOLO", False, "No model in models/")
    except Exception as e:
        return ComponentStatus("OmniParser YOLO", False, str(e))


def _check_tts() -> ComponentStatus:
    try:
        from ice.config import cfg
        try:
            import kokoro  # noqa: F401
            return ComponentStatus("TTS", True, f"Kokoro (voice: {cfg.piper.voice})")
        except ImportError:
            pass
        piper = cfg.piper.model_path
        if Path(str(piper)).exists():
            return ComponentStatus("TTS", True, f"Piper ({Path(str(piper)).name})")
        return ComponentStatus("TTS", True, "Windows SAPI (fallback)")
    except Exception as e:
        return ComponentStatus("TTS", False, str(e))


def _check_groq() -> ComponentStatus:
    try:
        from ice.config import cfg
        key = cfg.groq.api_key
        if not key or key == "your_groq_api_key_here":
            return ComponentStatus("Groq LLM", False, "API key not set")
        return ComponentStatus("Groq LLM", True, cfg.groq.model)
    except Exception as e:
        return ComponentStatus("Groq LLM", False, str(e))


def _check_openrouter() -> ComponentStatus:
    try:
        from ice.config import cfg
        key = cfg.openrouter.api_key
        if not key or key == "your_openrouter_api_key_here":
            return ComponentStatus("OpenRouter", False, "API key not set")
        return ComponentStatus("OpenRouter", True, cfg.openrouter.model)
    except Exception as e:
        return ComponentStatus("OpenRouter", False, str(e))


def _check_nvidia() -> ComponentStatus:
    try:
        from ice.config import cfg
        if not cfg.nvidia.is_configured:
            return ComponentStatus("NVIDIA NIM", False, "API key not set")
        return ComponentStatus("NVIDIA NIM", True, cfg.nvidia.model)
    except Exception as e:
        return ComponentStatus("NVIDIA NIM", False, str(e))


def _check_visionnet() -> ComponentStatus:
    try:
        from ice.config import cfg
        from ice.vision_net import get_net
        if not cfg.vision_net.enabled:
            return ComponentStatus("VisionNet", True, "Disabled (set VISION_NET_ENABLED=1 to enable)")
        net = get_net()
        ckpt = cfg.vision_net.checkpoint_path
        if Path(str(ckpt)).exists():
            return ComponentStatus("VisionNet", True, f"Operational (Neural Checkpoint: {Path(str(ckpt)).name})")
        if net.is_production_ready:
            return ComponentStatus("VisionNet", True, "Operational (Self-Sufficient Production Engine)")
        return ComponentStatus("VisionNet", False, "Initialization failed")
    except Exception as e:
        return ComponentStatus("VisionNet", False, str(e))


def _check_mcp(server_name: str) -> ComponentStatus:
    try:
        from ice.mcp.runtime import get_mcp_status
        ok = get_mcp_status(server_name)
        if ok:
            return ComponentStatus(f"MCP {server_name}", True, "Connected")
        return ComponentStatus(f"MCP {server_name}", False, "Not connected")
    except Exception:
        return ComponentStatus(f"MCP {server_name}", False, "Runtime unavailable")


def _check_rea() -> ComponentStatus:
    try:
        from ice.config import cfg
        if not cfg.rea.enabled:
            return ComponentStatus("REA Reverse Engineering", True, "Disabled in config")
        import shutil
        has_npx = shutil.which("npx") is not None
        if has_npx:
            return ComponentStatus("REA Reverse Engineering", True, "Ready (npx rea-agents MCP)")
        return ComponentStatus("REA Reverse Engineering", False, "npx not found on PATH")
    except Exception as e:
        return ComponentStatus("REA Reverse Engineering", False, str(e))


def get_health_report() -> list[ComponentStatus]:
    """Run all component checks and return a list of ComponentStatus objects."""
    checks = [
        _check_wake_word,
        _check_whisper,
        _check_omniparser,
        _check_tts,
        _check_groq,
        _check_openrouter,
        _check_nvidia,
        _check_visionnet,
        _check_rea,
        lambda: _check_mcp("Gmail"),
        lambda: _check_mcp("Google Workspace"),
    ]
    results: list[ComponentStatus] = []
    for fn in checks:
        try:
            results.append(fn())
        except Exception as e:
            results.append(ComponentStatus("Unknown", False, f"Check failed: {e}"))
    return results


def format_health_report() -> str:
    """Return a plain-text health report for display in the pill UI."""
    report = get_health_report()
    lines = ["\u2500\u2500 Ice AI Health Status \u2500\u2500"]
    for s in report:
        lines.append(str(s))
    lines.append("")
    n_fail = sum(1 for s in report if not s.ok)
    lines.append("🟢 All systems operational" if n_fail == 0 else f"🔴 {n_fail} component(s) need attention")
    return "\n".join(lines)
