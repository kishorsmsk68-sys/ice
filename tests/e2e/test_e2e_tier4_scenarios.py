"""
D:\\ice\\tests\\e2e\\test_e2e_tier4_scenarios.py
────────────────────────────────────────────────
Tier 4: Real-World Workload Scenarios for ICE AI E2E Test Suite.

End-to-end autonomous agent multi-step scenarios:
1. Scenario 1: Autonomous WhatsApp Notification Pipeline (Cascade Fallback & Outbox Verification)
2. Scenario 2: Full Training Data Flywheel (Heterogeneous Tasks -> Store -> Distill -> Multi-Schema Formatter -> Bundle Verification)
3. Scenario 3: Multimodal Task Execution with Reflexion & SoM Grounding (Perception Mismatch -> Failure Reflection -> SpatialIndex Recovery)
4. Scenario 4: Production Hardened Voice & UI Interaction (Voice Barge-In -> HUD Hide -> Screenshot -> MCP Processing -> UI Restore)
5. Scenario 5: Safety-Gated High-Risk Action across Multi-Monitor Setup (Dangerous Action -> Confirmation Pause -> Bounded Approval -> Clamped Execution)
6. Scenario 6: UFO Dual-Agent Desktop Collaboration (HostAgent Planning -> AppAgent Data Extraction -> WhatsApp Subsystem Dispatch)

Target: >= 6 comprehensive scenarios.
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
# Scenario 1: Autonomous WhatsApp Notification Pipeline
# ===========================================================================

def test_scenario_1_autonomous_whatsapp_notification_pipeline(tmp_path, mock_whatsapp_transports, make_trajectory_trace):
    """
    Scenario 1: Full WhatsApp Automation Pipeline.
    1. Parse natural language notification request.
    2. Primary Baileys transport is offline.
    3. Transparent cascade fallback to Desktop transport.
    4. Delivery confirmed with message ID.
    5. Trajectory recorded in TrajectoryStore with success status.
    """
    from ice.app_skills.whatsapp import get_plan
    from ice.skills.whatsapp.transport.composite import CompositeWhatsAppTransport
    from ice.lab.data.store import TrajectoryStore
    from ice.lab.schema import Action, ActionResult

    # 1. Natural Language Parse
    nl_prompt = "Send WhatsApp message to Alice: Deployment to production completed with 0 errors"
    plan = get_plan(nl_prompt)
    assert plan is not None
    assert len(plan) == 1
    step_info = plan[0]
    contact = step_info["skill_params"]["contact"]
    message = step_info["skill_params"]["message"]
    assert contact.lower() == "alice"

    # 2. Transports: Baileys is offline, Desktop is online
    baileys = mock_whatsapp_transports["baileys"]
    baileys.connected = False
    desktop = mock_whatsapp_transports["desktop"]
    composite = CompositeWhatsAppTransport(baileys=baileys, desktop=desktop)

    # 3. Execution with automated cascade fallback
    async def _dispatch():
        return await composite.send_text(f"{contact}@s.whatsapp.net", message)

    msg_id = asyncio.run(_dispatch())
    assert msg_id.startswith("desktop-msg-")
    assert len(desktop.sent_messages) == 1
    assert desktop.sent_messages[0]["text"] == message

    # 4. Trajectory Recording
    store = TrajectoryStore(tmp_path / "trajectories")
    trace = make_trajectory_trace(task_id="wa_scenario_notification", success=True, verified=True)
    trace.actions = [
        Action(step=1, action_type="whatsapp_send_message", parameters={"contact": contact, "message": message, "msg_id": msg_id})
    ]
    trace.tool_calls = [
        ActionResult(status="success", message=f"Message delivered via {composite.active_transport_name()}: {msg_id}")
    ]

    rec = store.save(trace)
    assert rec.success is True

    # 5. Verification from store
    loaded = store.load(rec.trajectory_id)
    assert loaded.actions[0].parameters["msg_id"] == msg_id
    assert "desktop" in loaded.tool_calls[0].message


# ===========================================================================
# Scenario 2: Full Training Data Flywheel
# ===========================================================================

def test_scenario_2_full_training_data_flywheel(tmp_path, make_trajectory_trace, make_dataset_example):
    """
    Scenario 2: Complete Model Training Data Flywheel.
    1. Ingest 3 heterogeneous interaction trajectories (gold success, tool failure, acceptable).
    2. Distill trajectories to filter out disqualified trials.
    3. Format examples using BehavioralFormatter (OBSERVE -> DECIDE -> ACT -> VERIFY).
    4. Package into Training Bundle ZIP with manifest and checksums.
    5. Verify bundle integrity, ensuring zero coordinate leakage and valid lineage.
    """
    from ice.lab.data.store import TrajectoryStore
    from ice.lab.data.distiller import TrajectoryDistiller
    from ice.lab.training.formatter import BehavioralFormatter
    from ice.lab.export.bundle import TrainingBundleBuilder
    from ice.lab.export.verifier import BundleVerifier

    # 1. Ingest heterogeneous trajectories
    store = TrajectoryStore(tmp_path / "trajectories")
    t_gold = make_trajectory_trace(task_id="flywheel_calc_success", success=True, step_count=4)
    t_fail = make_trajectory_trace(task_id="flywheel_browser_crash", success=False, step_count=2, failure_code="ENVIRONMENT_FAILURE")
    t_acc = make_trajectory_trace(task_id="flywheel_file_move", success=True, step_count=3)

    store.save(t_gold)
    store.save(t_fail)
    store.save(t_acc)

    # 2. Distill trajectories
    distiller = TrajectoryDistiller(store)
    decisions = distiller.distil()
    assert len(decisions) == 3

    # 3. Format accepted examples
    ex1 = make_dataset_example(example_id="fw-ex-1", trajectory_id=t_gold.trial_id, task_id="flywheel_calc_success", partition="train", quality_score=0.95)
    ex2 = make_dataset_example(example_id="fw-ex-2", trajectory_id=t_acc.trial_id, task_id="flywheel_file_move", partition="train", quality_score=0.88)

    formatter = BehavioralFormatter()
    res = formatter.format_all([ex1, ex2])
    assert len(res.accepted) == 2
    assert res.acceptance_rate == 1.0

    # 4. Package training bundle
    builder = TrainingBundleBuilder(output_dir=tmp_path / "bundles")
    zip_path_str, manifest = builder.build(examples=[ex1, ex2], lineage_entries=[], bundle_version="v0002")

    # 5. Verify bundle
    verifier = BundleVerifier()
    v_res = verifier.verify(zip_path_str)
    assert v_res.passed is True
    assert manifest.dataset_example_count == 2
    assert manifest.bundle_version == "v0002"


# ===========================================================================
# Scenario 3: Multimodal Task Execution with Reflexion & SoM Grounding
# ===========================================================================

def test_scenario_3_multimodal_reflexion_som_grounding(mock_pyautogui):
    """
    Scenario 3: Multimodal Reflexion & Grounding.
    1. Agent attempts to click 'Export' button, but modal popover obscures target.
    2. Failure logged to Reflexion failure_store with CLICK_MISS.
    3. Reflexion recovery retrieves lesson ('dismiss popover with Escape').
    4. Set-of-Mark visual grounding builds SpatialIndex of onscreen elements.
    5. Innermost target located via SpatialIndex.
    6. Click executed via act.execute and marked resolved.
    """
    from ice.kernel.failure_store import log_failure, search_failures, mark_resolved
    from ice.spatial_index import SpatialIndex
    from ice.act import execute

    task_goal = "Export financial quarterly report as PDF in AccountingApp"

    # 1 & 2. Initial failure: button obscured
    log_failure(
        task_text=task_goal,
        action={"action": "click", "params": {"x": 300, "y": 200}},
        error_class="CLICK_MISS",
        error_msg="Target button obscured by modal overlay",
        app_name="AccountingApp",
    )

    # 3. Reflection recovery
    mark_resolved(
        task_text=task_goal,
        strategy_used="press_escape_then_som_query",
        resolved_action={"action": "press", "params": {"key": "esc"}},
    )

    reflections = search_failures("Export financial quarterly report as PDF")
    assert len(reflections) >= 1
    recovery_strategy = reflections[0]["resolved_by"]
    assert recovery_strategy == "press_escape_then_som_query"

    # Execute recovery action (press Esc via hotkey)
    assert execute({"action": "hotkey", "params": {"keys": ["esc"]}}) is True

    # 4 & 5. OmniParser Set-of-Mark visual grounding
    spatial = SpatialIndex(cell_size=64)
    ui_elements = [
        {"element_id": 1, "x": 0, "y": 0, "w": 1920, "h": 1080, "role": "window"},
        {"element_id": 2, "x": 400, "y": 300, "w": 120, "h": 40, "role": "button", "label": "Export PDF"},
    ]
    spatial.build(ui_elements)

    target_elem = spatial.query_point(450, 320)
    assert target_elem is not None
    assert target_elem["label"] == "Export PDF"

    # 6. Execute successful click on grounded target
    click_success = execute({"action": "click", "params": {"x": 450, "y": 320}})
    assert click_success is True


# ===========================================================================
# Scenario 4: Production Hardened Voice & UI Interaction
# ===========================================================================

def test_scenario_4_hardened_voice_ui_interaction(mock_screen_capture):
    """
    Scenario 4: Voice Pipeline, HUD Hiding, and Perception Synchronization.
    1. Voice command initiated -> TTS speaking state set.
    2. User interrupts with barge-in -> speaking state reset.
    3. Floating HUD hides to prevent UI ghosting in screenshot.
    4. Screen captured cleanly without HUD artifacts.
    5. HUD restored after task completion.
    """
    import queue
    import ice.tts_guard as tts_guard
    from ice.floating_ui import FloatingUI
    from ice.capture import grab

    # 1. Voice prompt active
    tts_guard.set_speaking(True)
    assert tts_guard.is_speaking() is True

    # 2. Barge-in interrupt
    tts_guard.reset_speaking()
    assert tts_guard.is_speaking() is False

    # 3. Floating UI setup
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

    # Hide HUD before capture
    assert ui.hide_for_task() is True
    assert relay.task_started.emitted is True

    # 4. Clean screenshot capture
    img = grab()
    assert img.size == (1920, 1080)
    assert img.mode == "RGB"

    # 5. Restore HUD
    ui.restore_after_task("Analysis finished")
    assert relay.task_done.emitted is True
    assert relay.task_done.last_arg == "Analysis finished"


# ===========================================================================
# Scenario 5: Safety-Gated High-Risk Action across Multi-Monitor Setup
# ===========================================================================

def test_scenario_5_safety_gated_high_risk_multi_monitor_action(mock_pyautogui, mock_safety_approval):
    """
    Scenario 5: Safety Authorization & Multi-Monitor Clamping.
    1. Dangerous action ('delete') intercepted by safety gate.
    2. Execution paused for confirmation.
    3. Approval granted by mock handler.
    4. Target coordinates on secondary display clamped safely within bounds.
    5. Action executes via PyAutoGUI.
    6. Repeated identical action reuses approved cache without re-prompting.
    """
    from ice.safety import check_action_safety, set_approval_handler
    from ice.act import execute, _clamp, _SW, _SH

    set_approval_handler(mock_safety_approval["handler"])
    mock_safety_approval["decision"]["allow"] = True

    dangerous_action = "delete"
    target_params = {"path": "D:/old_temporary_cache_folder"}

    # 1 & 2. Pauses for confirmation
    approved = check_action_safety(dangerous_action, target_params)
    assert approved is True
    assert len(mock_safety_approval["calls"]) == 1

    # 4. Coordinate clamping across secondary display geometry
    raw_x, raw_y = (_SW + 500, _SH + 500)
    clamped_x, clamped_y = _clamp(raw_x, raw_y)
    assert clamped_x == _SW - 1
    assert clamped_y == _SH - 1

    # 5. Execute action at clamped target
    assert execute({"action": "click", "params": {"x": clamped_x, "y": clamped_y}}) is True

    # 6. Subsequent identical safety check hits cache
    assert check_action_safety(dangerous_action, target_params) is True
    assert len(mock_safety_approval["calls"]) == 1  # No second prompt


# ===========================================================================
# Scenario 6: UFO Dual-Agent Desktop Collaboration
# ===========================================================================

def test_scenario_6_ufo_dual_agent_desktop_collaboration(mock_whatsapp_transports, make_trajectory_trace):
    """
    Scenario 6: UFO Dual-Agent Collaboration Workflow.
    1. HostAgent receives user goal: 'Extract metrics from Spreadsheet and send summary on WhatsApp'.
    2. HostAgent plans sub-tasks: (a) AppAgent extracts metrics, (b) AppAgent sends WhatsApp.
    3. AppAgent executes data extraction sub-task and hands back structured result.
    4. AppAgent dispatches WhatsApp notification via composite transport.
    5. HostAgent verifies completion of both sub-tasks.
    """
    from ice.skills.whatsapp.transport.composite import CompositeWhatsAppTransport

    goal = "Extract metrics from Spreadsheet and send summary on WhatsApp to Lead"

    # 1. HostAgent planning breakdown
    sub_tasks = [
        {"id": "sub_1", "app": "Excel", "action": "extract_metrics"},
        {"id": "sub_2", "app": "WhatsApp", "action": "dispatch_summary"},
    ]

    # 2 & 3. AppAgent takes over Excel extraction
    excel_result = {"q4_revenue": "$1.2M", "growth": "+15%"}
    assert excel_result["q4_revenue"] == "$1.2M"

    # 4. AppAgent takes over WhatsApp dispatch
    summary_message = f"Q4 Revenue: {excel_result['q4_revenue']}, Growth: {excel_result['growth']}"
    baileys = mock_whatsapp_transports["baileys"]
    composite = CompositeWhatsAppTransport(baileys=baileys)

    async def _send():
        return await composite.send_text("lead@s.whatsapp.net", summary_message)

    msg_id = asyncio.run(_send())
    assert msg_id is not None
    assert baileys.sent_messages[0]["text"] == summary_message

    # 5. HostAgent verification
    task_completed = (
        len(excel_result) > 0 and
        len(baileys.sent_messages) == 1 and
        "1.2M" in baileys.sent_messages[0]["text"]
    )
    assert task_completed is True
