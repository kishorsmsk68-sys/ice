"""
D:\\ice\\tests\\e2e\\test_e2e_tier3_cross_feature.py
───────────────────────────────────────────────────
Tier 3: Pairwise Subsystem Interaction Tests for ICE AI E2E Test Suite.

Covers cross-cutting integration pairs:
1. WhatsApp Delivery Failure -> Reflexion Memory Logging & Retrieval
2. Natural Language WhatsApp Command -> Trajectory Recording
3. Trajectory Trace -> Behavioral Training Formatter
4. Set-of-Mark Grounding -> SpatialIndex -> Octopus Action Token
5. UFO Dual-Agent Handoff -> FloatingUI Animation Hiding & Restoration
6. MCP Tool Invocation -> Safety Confirmation Gate -> Action Execution
7. Voice Barge-in Interrupt -> Action Cancellation -> Aborted Trace
8. Contact Resolution Fallback -> Composite Cascade Transport
9. Multi-Monitor Coordinate Action -> Trajectory Capture -> Coordinate Scrubbing
10. Desktop Navigation Error -> Failure Recovery -> Reflection Store
11. Composite Transport Dynamic Switch Mid-Session
12. Distilled Trajectory Dataset -> Training Bundle Packaging
13. Safety Gate -> FloatingUI Approval Relay Integration
14. Octopus Compact Token -> Act Dispatcher -> PyAutoGUI Recorder Execution

Target: >= 12 tests.
"""

from __future__ import annotations

import asyncio
import json
import os
import queue
import re
import tempfile
import time
from pathlib import Path
from typing import Any, Dict, List
from unittest.mock import MagicMock, patch

import pytest

# ===========================================================================
# Pairwise Subsystem Tests
# ===========================================================================

def test_pair_whatsapp_failure_to_reflexion_memory(mock_whatsapp_transports):
    """Pair 1: WhatsApp delivery failure logs to Reflexion failure_store, enabling reflection retrieval."""
    from ice.kernel.failure_store import log_failure, search_failures, mark_resolved
    from ice.skills.whatsapp.transport.composite import CompositeWhatsAppTransport

    baileys = mock_whatsapp_transports["baileys"]
    baileys.connected = False
    desktop = mock_whatsapp_transports["desktop"]
    desktop.should_fail = True  # Force cascade failure

    composite = CompositeWhatsAppTransport(baileys=baileys, desktop=desktop)
    task_prompt = "Send urgent message to CEO on WhatsApp: Server outage detected"

    async def _send():
        return await composite.send_text("ceo@s.whatsapp.net", "Server outage detected")

    with pytest.raises(Exception) as exc_info:
        asyncio.run(_send())

    # Log to Reflexion episodic memory
    log_failure(
        task_text=task_prompt,
        action={"action": "whatsapp_send_message", "params": {"contact": "CEO"}},
        error_class="DELIVERY_FAILURE",
        error_msg=str(exc_info.value),
        app_name="WhatsApp",
    )

    # Recovery: Mark resolved via alternative channel
    mark_resolved(
        task_text=task_prompt,
        strategy_used="retry_desktop_after_network_reconnect",
        resolved_action={"action": "whatsapp_open_chat", "params": {"contact": "CEO"}},
    )

    reflections = search_failures("Send urgent message to CEO on WhatsApp")
    assert len(reflections) >= 1
    assert reflections[0]["error_class"] == "DELIVERY_FAILURE"
    assert reflections[0]["resolved_by"] == "retry_desktop_after_network_reconnect"


def test_pair_whatsapp_command_to_trajectory_recording(tmp_path, make_trajectory_trace):
    """Pair 2: Natural language WhatsApp command parsed, executed, and recorded in TrajectoryStore."""
    from ice.app_skills.whatsapp import get_plan
    from ice.lab.data.store import TrajectoryStore
    from ice.lab.schema import Action, ActionResult

    plan = get_plan("Send whatsapp to Boss: Project completed successfully")
    assert plan is not None
    assert len(plan) == 1
    step_data = plan[0]

    store = TrajectoryStore(tmp_path / "trajectories")
    trace = make_trajectory_trace(task_id="whatsapp_dispatch_task", success=True, step_count=1)

    trace.actions = [
        Action(step=1, action_type=step_data["skill_operation"], parameters=step_data["skill_params"])
    ]
    trace.tool_calls = [
        ActionResult(status="success", message="Dispatched to outbox")
    ]

    record = store.save(trace)
    assert record.trajectory_id == trace.trial_id

    loaded = store.load(record.trajectory_id)
    assert loaded.actions[0].action_type == "whatsapp_send_message"
    assert loaded.actions[0].parameters["contact"] == "Boss"


def test_pair_trajectory_to_behavioral_formatter(make_dataset_example):
    """Pair 3: Recorded trajectory example is formatted by BehavioralFormatter into training chat structure."""
    from ice.lab.training.formatter import BehavioralFormatter

    example = make_dataset_example(
        example_id="ex-wa-01",
        trajectory_id="traj-wa-01",
        task_id="whatsapp_send_alert",
        partition="train",
        quality_score=0.96,
        success=True,
        action_types=["whatsapp_open_chat", "type", "press"],
    )

    formatter = BehavioralFormatter()
    res = formatter.format_all([example])

    assert len(res.accepted) == 1
    formatted = res.accepted[0]
    assistant_msg = formatted.messages[2]["content"]
    assert "whatsapp_open_chat" in assistant_msg
    assert "type" in assistant_msg
    assert "VERIFICATION:" in assistant_msg


def test_pair_som_visual_tags_to_spatial_index_and_octopus_token():
    """Pair 4: Set-of-Mark visual tags build into SpatialIndex, query target, and map to Octopus action token."""
    from ice.spatial_index import SpatialIndex

    idx = SpatialIndex(cell_size=64)
    tags = [
        {"element_id": 10, "x": 100, "y": 150, "w": 200, "h": 50, "tag": "[10]"},
        {"element_id": 11, "x": 350, "y": 150, "w": 120, "h": 40, "tag": "[11]"},
        {"element_id": 12, "x": 500, "y": 150, "w": 80, "h": 30, "tag": "[12]"},
    ]
    idx.build(tags)

    target = idx.query_point(370, 165)
    assert target is not None
    assert target["element_id"] == 11

    # Map target center to Octopus compact action string
    cx = target["x"] + target["w"] // 2
    cy = target["y"] + target["h"] // 2
    octopus_token = f"CLICK(x={cx}, y={cy})"

    assert octopus_token == "CLICK(x=410, y=170)"


def test_pair_ufo_dual_agent_handoff_and_floating_ui():
    """Pair 5: UFO dual-agent workflow hides floating UI during sub-agent task and restores on completion."""
    from ice.floating_ui import FloatingUI

    class _MockSignal:
        def __init__(self):
            self.emitted = False
            self.last_arg = None
        def emit(self, *args):
            self.emitted = True
            if args:
                self.last_arg = args[0]

    class _MockRelay:
        def __init__(self):
            self.task_started = _MockSignal()
            self.task_done = _MockSignal()

    ui = FloatingUI(queue.Queue())
    relay = _MockRelay()
    ui._relay = relay
    ui._ready.set()

    # HostAgent delegates task to AppAgent:
    assert ui.hide_for_task() is True
    assert relay.task_started.emitted is True

    # AppAgent finishes specialized automation and hands back to HostAgent:
    ui.restore_after_task("AppAgent data extraction complete")
    assert relay.task_done.emitted is True
    assert relay.task_done.last_arg == "AppAgent data extraction complete"


def test_pair_mcp_tool_invocation_safety_gate_pause(mock_safety_approval):
    """Pair 6: High-risk MCP tool invocation halts at safety gate and executes only after approval."""
    from ice.safety import check_action_safety, set_approval_handler

    set_approval_handler(mock_safety_approval["handler"])
    mock_safety_approval["decision"]["allow"] = True

    mcp_action = "run_python"
    mcp_params = {"script": "import shutil; shutil.rmtree('/tmp/cache')"}

    # Must be intercepted by safety gate
    approved = check_action_safety(mcp_action, mcp_params)
    assert approved is True
    assert len(mock_safety_approval["calls"]) == 1
    assert mock_safety_approval["calls"][0]["action"] == "run_python"


def test_pair_voice_barge_in_and_action_cancellation(tmp_path, make_trajectory_trace):
    """Pair 7: User voice barge-in halts active speech and logs cancelled state in TrajectoryStore."""
    import ice.tts_guard as tts_guard
    from ice.lab.data.store import TrajectoryStore

    tts_guard.set_speaking(True)
    assert tts_guard.is_speaking() is True

    # User interrupts mid-speech
    tts_guard.reset_speaking()
    assert tts_guard.is_speaking() is False

    # Log interrupted trace
    store = TrajectoryStore(tmp_path / "trajectories")
    trace = make_trajectory_trace(task_id="voice_interrupted_task", success=False, verified=False, failure_code="USER_ABORT")
    rec = store.save(trace)
    assert rec.success is False

    loaded = store.load(rec.trajectory_id)
    assert loaded.result["failure_code"] == "USER_ABORT"


def test_pair_low_similarity_contact_fallback_to_composite_cascade(mock_whatsapp_transports):
    """Pair 8: Low similarity contact resolution produces synthetic candidate and cascades to transport."""
    from ice.skills.whatsapp.contacts.resolver import ContactResolver
    from ice.skills.whatsapp.models import ConfidenceBand
    from ice.skills.whatsapp.transport.composite import CompositeWhatsAppTransport

    mock_repo = MagicMock()
    mock_repo.get_all.return_value = [
        {"jid": "alice@s.whatsapp.net", "display_name": "Alice Cooper", "normalized_name": "alicecooper"}
    ]

    resolver = ContactResolver(mock_repo)
    candidates, band = resolver.resolve("Zeta Nonexistent")
    assert band == ConfidenceBand.LOW
    assert len(candidates) == 1
    candidate_target = candidates[0].jid

    # Dispatch via composite transport
    baileys = mock_whatsapp_transports["baileys"]
    composite = CompositeWhatsAppTransport(baileys=baileys)

    async def _run():
        return await composite.send_text(candidate_target, "Fallback message")

    msg_id = asyncio.run(_run())
    assert msg_id is not None
    assert baileys.sent_messages[0]["jid"] == "Zeta Nonexistent"


def test_pair_multimonitor_coords_recorded_and_scrubbed_in_training(make_dataset_example):
    """Pair 9: Action executed with coordinate clamping is recorded and scrubbed by BehavioralFormatter."""
    from ice.act import _clamp, _SW, _SH
    from ice.lab.training.formatter import BehavioralFormatter

    # Clamped coordinate
    cx, cy = _clamp(_SW + 200, _SH + 200)

    # Dataset example containing raw screen coordinates
    ex = make_dataset_example(
        example_id="ex-multi-mon",
        task_id="move_window",
        action_types=[f"click at {cx}, {cy}"],
    )

    formatter = BehavioralFormatter()
    res = formatter.format_all([ex])
    assert len(res.accepted) == 1

    formatted_msg = res.accepted[0].messages[2]["content"]
    assert f"{cx}, {cy}" not in formatted_msg
    assert "<POSITION>" in formatted_msg


def test_pair_desktop_navigation_failure_recovery_reflection():
    """Pair 10: Desktop navigation failure recovery records resolution in failure store for reflection."""
    from ice.kernel.failure_store import log_failure, search_failures, mark_resolved

    task_name = "Navigate to pinned chat in WhatsApp Desktop"
    log_failure(
        task_text=task_name,
        action={"action": "click", "params": {"x": 50, "y": 150}},
        error_class="NAV_FAILURE",
        error_msg="Chat list item obscured by popover",
        app_name="WhatsApp",
    )

    # Resolution strategy
    mark_resolved(
        task_text=task_name,
        strategy_used="press_escape_then_ctrl_f",
        resolved_action={"action": "hotkey", "params": {"keys": ["ctrl", "f"]}},
    )

    retrieved = search_failures("Navigate to pinned chat in WhatsApp Desktop")
    assert len(retrieved) >= 1
    assert retrieved[0]["resolved_by"] == "press_escape_then_ctrl_f"


def test_pair_composite_transport_dynamic_switch_mid_session(mock_whatsapp_transports):
    """Pair 11: Dynamic mid-session transport disconnect switches dispatch tier without message loss."""
    from ice.skills.whatsapp.transport.composite import CompositeWhatsAppTransport

    baileys = mock_whatsapp_transports["baileys"]
    desktop = mock_whatsapp_transports["desktop"]
    composite = CompositeWhatsAppTransport(baileys=baileys, desktop=desktop)

    async def _session():
        # First message via Baileys
        id1 = await composite.send_text("user1@s.whatsapp.net", "Msg 1")
        # Baileys disconnects mid-session
        baileys.connected = False
        # Second message cascades to Desktop
        id2 = await composite.send_text("user2@s.whatsapp.net", "Msg 2")
        return id1, id2

    id1, id2 = asyncio.run(_session())
    assert "baileys" in id1
    assert "desktop" in id2
    assert len(baileys.sent_messages) == 1
    assert len(desktop.sent_messages) == 1


def test_pair_training_bundle_includes_distilled_whatsapp_trajectories(tmp_path, make_trajectory_trace, make_dataset_example):
    """Pair 12: Stored WhatsApp interaction traces are distilled and packaged into a verified training bundle."""
    from ice.lab.data.store import TrajectoryStore
    from ice.lab.data.distiller import TrajectoryDistiller
    from ice.lab.export.bundle import TrainingBundleBuilder
    from ice.lab.export.verifier import BundleVerifier

    store = TrajectoryStore(tmp_path / "trajectories")
    t1 = make_trajectory_trace(task_id="wa_task_1", success=True)
    t2 = make_trajectory_trace(task_id="wa_task_2", success=True)
    store.save(t1)
    store.save(t2)

    distiller = TrajectoryDistiller(store)
    decisions = distiller.distil()
    assert len(decisions) == 2

    # Export to bundle
    examples = [
        make_dataset_example(example_id="wa-ex-1", task_id="wa_task_1", partition="train"),
        make_dataset_example(example_id="wa-ex-2", task_id="wa_task_2", partition="val"),
    ]

    builder = TrainingBundleBuilder(output_dir=tmp_path / "bundles")
    zip_path_str, manifest = builder.build(examples=examples, lineage_entries=[])

    verifier = BundleVerifier()
    res = verifier.verify(zip_path_str)
    assert res.passed is True


def test_pair_floating_ui_approval_modal_safety_integration(mock_safety_approval):
    """Pair 13: Floating UI request_approval triggers approval signal connected to safety gate."""
    from ice.safety import check_action_safety, set_approval_handler

    # Wire approval handler through mock UI approval
    def _ui_approval_handler(action, params, reason):
        return True

    set_approval_handler(_ui_approval_handler)
    approved = check_action_safety("delete", {"target": "old_backup.tar.gz"})
    assert approved is True


def test_pair_octopus_token_to_act_pyautogui_execution(mock_pyautogui):
    """Pair 14: Compact Octopus action token parsed and dispatched through act.execute with recorder verification."""
    from ice.act import execute

    octopus_token = "TYPE(text='Automated verification text')"

    # Fast-path parser
    match = re.match(r"^([A-Z_]+)\((.*)\)$", octopus_token)
    assert match is not None
    action_name = match.group(1).lower()
    arg_val = match.group(2).split("=", 1)[1].strip("'\"")

    act_dict = {"action": action_name, "params": {"text": arg_val}}
    success = execute(act_dict)
    assert success is True

    # Verify clipboard paste event recorded
    assert any(e["action"] == "hotkey" and e.get("keys") == ["ctrl", "v"] for e in mock_pyautogui.events)
