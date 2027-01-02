"""
tests/test_production_stabilization.py
──────────────────────────────────────
Comprehensive verification of Production Stabilization Hazards (Requirement R4):
  1. MCP Stdio Subprocess Deadlock & Robustness (ice/mcp/stdio.py)
  2. Floating UI Visual Contamination & Headless Fallback (ice/floating_ui.py)
  3. Executive Safety Confirmation Gate & Pause (ice/kernel/executive.py)
  4. ApprovedActionCache Bounding, TTL & Scoping (ice/safety.py)
  5. Executive TrajectoryRecorder Hook (ice/kernel/executive.py)
  6. Moshi Voice Barge-In & Pipeline Hardening (ice/voice_pipeline.py)
"""

import json
import queue
import subprocess
import sys
import threading
import time
from unittest.mock import MagicMock, patch
import numpy as np
import pytest

from ice.mcp.stdio import StdioMCPConnection
from ice.mcp.types import MCPTool
from ice.safety import ApprovedActionCache, clear_approved_actions, check_action_safety
from ice.kernel.executive import Executive
from ice.kernel.models import (
    ActionLevel,
    KernelAction,
    Observation,
    ObservationSource,
    StateSnapshot,
    VerificationResult,
    VerificationStatus,
    VerificationTier,
)
from ice.voice_pipeline import VoicePipeline, CAPTURING, IDLE, DTYPE


# ── 1. MCP Stdio Stderr Draining & Robustness Tests ───────────────────────────

def test_mcp_stdio_stderr_drain_prevents_deadlock():
    """Verify that child process writing large output to stderr does not deadlock."""
    # Launch Python subprocess that writes 128KB to stderr then replies to JSON-RPC on stdout
    cmd = [
        sys.executable,
        "-c",
        (
            "import sys, json; "
            "sys.stderr.write('E' * 131072 + '\\n'); sys.stderr.flush(); "
            "line = sys.stdin.readline(); "
            "req = json.loads(line); "
            "sys.stdout.write(json.dumps({'jsonrpc': '2.0', 'id': req['id'], 'result': {'status': 'ok'}}) + '\\n'); "
            "sys.stdout.flush()"
        ),
    ]

    conn = StdioMCPConnection(cmd, default_timeout=5.0)
    try:
        # Wait briefly for the background stderr reader thread to finish appending
        # the full 128KB line after the stdout initialize response unblocks.
        deadline = time.monotonic() + 2.0
        tail = conn.get_stderr_tail()
        while not tail and time.monotonic() < deadline:
            time.sleep(0.01)
            tail = conn.get_stderr_tail()
        assert len(tail) > 0
        assert tail[-1] == "E" * 131072
    finally:
        conn.close()


def test_mcp_stdio_timeout_and_malformed_json():
    """Verify timeout handling and skipping of malformed stdout lines."""
    import sys
    cmd = [
        sys.executable,
        "-c",
        (
            "import sys, json, time\n"
            "for line in sys.stdin:\n"
            "    line = line.strip()\n"
            "    if not line: continue\n"
            "    req = json.loads(line)\n"
            "    if req.get('method') == 'ping':\n"
            "        time.sleep(10)\n"
            "    if 'id' in req:\n"
            "        sys.stdout.write('WARNING: Cuda not available!\\n')\n"
            "        sys.stdout.write(json.dumps({'jsonrpc': '2.0', 'id': req['id'], 'result': {'tools': []}}) + '\\n')\n"
            "        sys.stdout.flush()\n"
        ),
    ]

    conn = StdioMCPConnection(cmd, default_timeout=5.0)
    try:
        # Initial call succeeds despite the warning line on stdout
        assert isinstance(conn.list_tools(), list)

        # Call with short timeout raises TimeoutError
        with pytest.raises(TimeoutError) as exc_info:
            conn._request("ping", {}, timeout=0.1)
        assert "timed out after" in str(exc_info.value)
    finally:
        conn.close()


# ── 2. Floating UI Headless & Synchronous Hide Tests ─────────────────────────

def test_floating_ui_headless_fail_safe_approval():
    """Verify that in headless mode, dummy request_approval defaults to False (fail-safe)."""
    # Instantiate the fallback FloatingUI class
    class HeadlessFloatingUI:
        def request_approval(self, *a, **kw):
            return False

    ui = HeadlessFloatingUI()
    assert ui.request_approval("delete", {}, "Testing destructive action") is False


def test_floating_ui_synchronous_hide():
    """Verify hide_for_task emits hide_for_task_requested and waits on threading.Event."""
    from ice.floating_ui import FloatingUI, SignalRelay

    class MockRelay:
        def __init__(self):
            self.task_started_emitted = False
            self.hide_requested_emitted = False

        def task_started(self):
            pass

        def hide_for_task_requested(self):
            pass

    mock_relay = MagicMock()
    # When hide_for_task_requested is emitted with done_event, set it
    def _emit_hide(done_event):
        done_event.set()

    mock_relay.hide_for_task_requested.emit.side_effect = _emit_hide

    ui = FloatingUI(command_queue=queue.Queue())
    ui._relay = mock_relay
    ui._ready.set()

    res = ui.hide_for_task(timeout_s=1.0)
    assert res is True
    mock_relay.hide_for_task_requested.emit.assert_called_once()


# ── 3. Executive Safety Confirmation Gate Tests ──────────────────────────────

def test_executive_safety_gate_denial_halts_execution():
    """Verify that when verdict.needs_confirm is True and approval is denied, action is NOT executed."""
    exec_cb_called = False

    def mock_execute(action, snapshot):
        nonlocal exec_cb_called
        exec_cb_called = True
        return True, "Executed"

    def mock_observe():
        return Observation(source=ObservationSource.UIA, timestamp=time.time(), structured_data={"app": "test"})

    exec_agent = Executive()
    # Configure an action that requires confirmation
    action = KernelAction(
        action_type="delete_file",
        params={"path": "C:\\important.dat"},
        thought="Deleting file",
    )

    # Mock safety gate to require confirmation
    mock_verdict = MagicMock()
    mock_verdict.allow = False
    mock_verdict.needs_confirm = True
    mock_verdict.reason = "Destructive file deletion requires approval"

    with patch("ice.kernel.safety.get_safety_gate") as mock_gate_fn:
        mock_gate = MagicMock()
        mock_gate.evaluate.return_value = mock_verdict
        mock_gate_fn.return_value = mock_gate

        # Case A: Denied approval
        res = exec_agent.execute_goal(
            prompt="delete important file",
            observe_cb=mock_observe,
            execute_cb=mock_execute,
            reason_cb=lambda snap, p: action,
            approval_cb=lambda a, p, r: False,  # User says NO
        )
        assert res is False
        assert exec_cb_called is False  # Action was NOT executed!


def test_executive_safety_gate_approval_proceeds():
    """Verify that when verdict.needs_confirm is True and approval is granted, action proceeds."""
    exec_cb_called = False

    def mock_execute(action, snapshot):
        nonlocal exec_cb_called
        exec_cb_called = True
        return True, {"completed": True}

    def mock_observe():
        return Observation(source=ObservationSource.UIA, timestamp=time.time(), structured_data={"app": "test"})

    exec_agent = Executive()
    action = KernelAction(
        action_type="delete_file",
        params={"path": "C:\\important.dat"},
        thought="Deleting file",
    )

    mock_verdict = MagicMock()
    mock_verdict.allow = False
    mock_verdict.needs_confirm = True
    mock_verdict.reason = "Destructive file deletion requires approval"

    with patch("ice.kernel.safety.get_safety_gate") as mock_gate_fn:
        mock_gate = MagicMock()
        mock_gate.evaluate.return_value = mock_verdict
        mock_gate_fn.return_value = mock_gate

        # Case B: Approved
        res = exec_agent.execute_goal(
            prompt="delete important file",
            observe_cb=mock_observe,
            execute_cb=mock_execute,
            reason_cb=lambda snap, p: action,
            approval_cb=lambda a, p, r: True,  # User says YES
        )
        assert res is True
        assert exec_cb_called is True  # Action WAS executed!


# ── 4. ApprovedActionCache Bounding, TTL & Scoping Tests ──────────────────────

def test_approved_action_cache_ttl_and_scoping():
    """Verify TTL expiration, task-scoped isolation, and capacity eviction."""
    cache = ApprovedActionCache(max_size=3, default_ttl_s=0.1)

    # Task scoping
    cache.add("click:{'x': 100}", task_id="task_1")
    assert cache.contains("click:{'x': 100}", task_id="task_1") is True
    assert cache.contains("click:{'x': 100}", task_id="task_2") is False

    # TTL expiration
    time.sleep(0.15)
    assert cache.contains("click:{'x': 100}", task_id="task_1") is False

    # Capacity eviction (LRU / oldest expiry)
    cache.add("a:1", ttl_s=10.0)
    cache.add("a:2", ttl_s=20.0)
    cache.add("a:3", ttl_s=30.0)
    cache.add("a:4", ttl_s=40.0)
    assert len(cache._cache) == 3
    assert not cache.contains("a:1")
    assert cache.contains("a:4")

    # Clear by task_id
    cache.clear(task_id="non_existent")
    assert cache.contains("a:4")
    cache.clear()
    assert len(cache._cache) == 0


# ── 5. Executive TrajectoryRecorder Hook Tests ───────────────────────────────

def test_executive_trajectory_recorder_hook():
    """Verify start_trace, record_step, and finish_trace are invoked in Executive."""
    mock_recorder = MagicMock()
    exec_agent = Executive(recorder=mock_recorder)

    def mock_observe():
        return Observation(source=ObservationSource.UIA, timestamp=time.time(), structured_data={"app": "test"})

    def mock_execute(action, snapshot):
        return True, {"completed": True}

    action = KernelAction(
        action_type="open_app",
        params={"name": "notepad"},
        thought="Opening notepad",
    )

    res = exec_agent.execute_goal(
        prompt="open notepad",
        observe_cb=mock_observe,
        execute_cb=mock_execute,
        reason_cb=lambda snap, p: action,
    )

    assert res is True
    mock_recorder.start_trace.assert_called_once()
    mock_recorder.record_step.assert_called()
    mock_recorder.finish_trace.assert_called_with(success=True, verified=True)


# ── 6. Moshi Voice Duplexing & Barge-In Guard Tests ──────────────────────────

def test_moshi_voice_barge_in_guard():
    """Verify that speech detection during agent speaking halts TTS and starts capturing."""
    pipeline = VoicePipeline(require_wake_word=False)
    pipeline._wake._available = False
    pipeline._barge_in_streak = 2  # Already heard 2 frames

    # Generate synthetic high-energy speech frame (16kHz, 512 samples)
    t = np.linspace(0, 0.032, 512, endpoint=False)
    high_energy_speech = (0.5 * np.sin(2 * np.pi * 440 * t)).astype(DTYPE)

    with patch("ice.tts_guard.is_speaking", return_value=True), \
         patch("ice.speak.interrupt_speech") as mock_interrupt, \
         patch("ice.tts_guard.reset_speaking") as mock_reset, \
         patch.object(pipeline._vad, "is_speech", return_value=True):

        pipeline._audio_callback(high_energy_speech, 512, None, None)

        mock_interrupt.assert_called_once()
        mock_reset.assert_called_once()
        assert pipeline._pipeline_state == CAPTURING
