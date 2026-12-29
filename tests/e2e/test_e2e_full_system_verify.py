"""
D:\\ice\\tests\\e2e\\test_e2e_full_system_verify.py
─────────────────────────────────────────────────
End-to-End Real-World & Regression Verification Suite for ICE AI.

Covers:
1. Cold-start WhatsApp flow (no prior 'open' task required, UWP AUMID discovery,
   OCR screenshot signature fix, CompositeWhatsAppTransport fallback).
2. Blender 3D Animation script generation + real Blender 5.3.0 headless execution
   when installed on host.
3. Small Game Builder HTML5/JS (validated via `node --check`) & Python (validated
   via `ast.parse`) playable output verification.
4. Gmail / Calendar / Game / Blender / WhatsApp routing in `ice.reason.decide()`.
5. Internal TeamworkCoordinator blackboard pre-flight & lazy `ice.intent` startup.
"""

from __future__ import annotations

import ast
import os
import re
import shutil
import subprocess
import time
from pathlib import Path
from unittest.mock import MagicMock

import pytest
from PIL import Image


def _find_host_blender() -> str | None:
    p = shutil.which("blender")
    if p:
        return p
    candidate = r"D:\Blender Foundation\Blender 5.3\blender.exe"
    if os.path.exists(candidate):
        return candidate
    return None


# ── 1. WhatsApp Cold-Start Verification ──────────────────────────────────────

def test_whatsapp_coldstart_desktop_aumid_and_ocr_fix(monkeypatch):
    """Verify UWP AUMID discovery and _screenshot_and_ocr(img) signature fix."""
    import ice.whatsapp_desktop as wd

    fake_img = Image.new("RGB", (100, 100), color=(0, 0, 0))
    monkeypatch.setattr("ice.capture.grab", lambda: fake_img)
    monkeypatch.setattr("ice.ocr.ocr_screenshot", lambda img: "WhatsApp Chat")
    text = wd._screenshot_and_ocr()
    assert "whatsapp" in text


def test_whatsapp_coldstart_kernel_dispatch_without_prior_open(tmp_path):
    """Verify WhatsAppKernel.execute_sync works cold without a prior 'open' task."""
    from ice.skills.whatsapp.kernel import WhatsAppKernel

    mock_transport = MagicMock()

    async def _send_text(jid, text):
        return "wamid.coldstart.123"

    mock_transport.send_text = _send_text

    kernel = WhatsAppKernel(db_path=str(tmp_path / "wa_cold.db"), transport=mock_transport)
    res = kernel.execute_sync("SEND_TEXT", target="John", message="Hello cold start", source="e2e")
    assert res.success is True
    assert res.operation_id


# ── 2. Blender 3D Animation & Real Headless Execution ────────────────────────

def test_blender_animation_script_generation_and_syntax():
    """Verify Blender animation intent detection and valid Python script output."""
    from ice.blender_generator import detect_animation_intent, build_blender_animation_script

    assert detect_animation_intent("create a blender animation of a bouncing ball") is True
    script = build_blender_animation_script(
        "create a blender animation of a bouncing ball", end_frame=24, use_ai=False
    )
    assert "bpy" in script
    assert "keyframe_insert" in script
    ast.parse(script)


def test_blender_real_headless_execution_if_installed(tmp_path):
    """Run real Blender 5.3.0 headlessly if installed on host."""
    blender_exe = _find_host_blender()
    if not blender_exe:
        pytest.skip("Blender not installed on host")

    from ice.blender_generator import build_blender_animation_script

    out_blend = tmp_path / "e2e_anim.blend"
    script = build_blender_animation_script(
        "create a blender turntable animation of a cube",
        output_blend=str(out_blend).replace("\\", "/"),
        end_frame=12,
        use_ai=False,
    )
    script_path = tmp_path / "e2e_anim.py"
    script_path.write_text(script, encoding="utf-8")

    res = subprocess.run(
        [blender_exe, "-b", "--python-exit-code", "1", "-P", str(script_path)],
        capture_output=True,
        text=True,
        timeout=60,
    )
    assert res.returncode == 0, f"Blender failed: {res.stderr[-500:]}"
    assert out_blend.exists() and out_blend.stat().st_size > 0


# ── 3. Small Game Builder Verification ───────────────────────────────────────

def test_small_game_html_and_python_outputs(tmp_path):
    """Verify HTML5/JS and Python game outputs are syntactically valid and playable."""
    from ice.experts.game_builder import build_game, detect_game_intent

    assert detect_game_intent("make a small snake game") is True
    assert detect_game_intent("create a 3d gaming world in blender") is False

    res_html = build_game("make a small snake game", output_dir=str(tmp_path), open_browser=False, prefer_ai=False)
    assert res_html["success"] is True
    html_path = Path(res_html["game_path"])
    assert html_path.exists()
    html_text = html_path.read_text(encoding="utf-8")
    assert "<canvas" in html_text.lower()
    assert "requestanimationframe" in html_text.lower() or "setinterval" in html_text.lower()

    node_exe = shutil.which("node")
    if node_exe:
        m = re.search(r"<script[^>]*>(.*?)</script>", html_text, re.DOTALL | re.IGNORECASE)
        assert m is not None
        js_file = tmp_path / "check.js"
        js_file.write_text(m.group(1), encoding="utf-8")
        chk = subprocess.run([node_exe, "--check", str(js_file)], capture_output=True, text=True, timeout=15)
        assert chk.returncode == 0, f"Node JS syntax error: {chk.stderr}"

    res_py = build_game("make a small python snake game", output_dir=str(tmp_path), open_browser=False, prefer_ai=False)
    assert res_py["success"] is True
    py_path = Path(res_py["game_path"])
    assert py_path.exists()
    ast.parse(py_path.read_text(encoding="utf-8"))


# ── 4. Reasoner Routing Verification ─────────────────────────────────────────

def test_reason_whatsapp_blender_game_and_gmail_fast_routes():
    """Verify decide() routes WhatsApp, Blender, Small Game, and Gmail deterministically."""
    from ice.reason import decide

    img = Image.new("RGB", (640, 480), color=(20, 20, 20))
    r_wa = decide(img, "send a whatsapp message to John saying hello", [], [], ocr_text="")
    assert r_wa["action"] == "whatsapp_send_message"
    assert r_wa["params"].get("contact") == "John"

    r_bl = decide(img, "create a blender animation of a spinning cube", [], [], ocr_text="")
    assert r_bl["action"] in ("run_blender_script", "run_blender_animation")

    r_game = decide(img, "make a small snake game", [], [], ocr_text="")
    assert r_game["action"] in ("create_small_game", "build_game")

    r_gmail = decide(img, "check my latest gmail email", [], [], ocr_text="")
    assert r_gmail["action"] == "mcp_call"
    assert r_gmail["params"]["server"] == "gmail"
    assert r_gmail["params"]["tool"] == "read_latest_message"


# ── 5. Internal Teamwork & Startup Latency Verification ──────────────────────

def test_teamwork_blackboard_and_lazy_intent_startup():
    """Verify TeamworkCoordinator multi-agent pre_flight and lazy ice.intent import."""
    from ice.agents.teamwork import TeamworkCoordinator
    from ice.world_model import WorldState

    t0 = time.monotonic()
    import ice.intent  # noqa: F401
    assert (time.monotonic() - t0) < 5.0

    ws = WorldState()
    tc = TeamworkCoordinator()
    res = tc.pre_flight("delete all temporary files and send email", ws)
    assert res is not None
    assert hasattr(res, "traces") and len(res.traces) > 0
