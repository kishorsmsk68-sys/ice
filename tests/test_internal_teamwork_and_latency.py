"""Tests for internal multi-agent teamwork, startup/network latency, and specialist wiring."""

from __future__ import annotations

import time
from unittest.mock import MagicMock, patch

import pytest


# ---------------------------------------------------------------------------
# 1. TeamworkCoordinator & Pre-Flight Shared Understanding
# ---------------------------------------------------------------------------

def test_teamwork_pre_flight_trivial_fast_path():
    from ice.agents.teamwork import TeamworkCoordinator
    from ice.world_model import WorldState

    ws = WorldState()
    coord = TeamworkCoordinator()
    t0 = time.perf_counter()
    report = coord.pre_flight("open notepad", world_state=ws)
    elapsed_ms = (time.perf_counter() - t0) * 1000.0

    assert report is not None
    assert elapsed_ms < 50.0  # Trivial fast-path should be near-instant
    assert len(ws.team_trace) >= 1
    assert any("[Teamwork:" in entry for entry in ws.team_trace)


def test_teamwork_pre_flight_coordinates_memory_vision_council():
    from ice.agents.teamwork import TeamworkCoordinator
    from ice.world_model import WorldState

    ws = WorldState()
    mem = MagicMock()
    mem.recall.return_value = ["Previously opened Blender in D:/ice/outputs/blender"]
    vis = MagicMock()
    vis.quick_context.return_value = {"active_window": "Desktop", "elements_count": 0}
    council = MagicMock()
    council.deliberate.return_value = MagicMock(
        risk="low",
        recommended_action="run_blender_animation",
        rationale="3D animation requested",
    )

    coord = TeamworkCoordinator()
    report = coord.pre_flight(
        "create a 3d bouncing ball animation in blender and render it",
        world_state=ws,
        memory_agent=mem,
        vision_agent=vis,
    )

    mem.recall.assert_called_once()
    vis.quick_context.assert_called_once()
    assert report.memory_lessons == ["Previously opened Blender in D:/ice/outputs/blender"]
    assert len(ws.team_trace) >= 1


# ---------------------------------------------------------------------------
# 2. Startup Latency & Adaptive Network Timeouts
# ---------------------------------------------------------------------------

def test_intent_classifier_lazy_load_fast():
    from ice.intent import IntentClassifier

    t0 = time.perf_counter()
    clf = IntentClassifier()
    elapsed = time.perf_counter() - t0
    assert elapsed < 1.0
    # Keyword fallback works immediately without loading sentence_transformers
    res = clf.classify("create a 3d bouncing ball animation in blender")
    intent_name = res[0] if isinstance(res, tuple) else res
    assert intent_name in ("blender_animation", "task", "os_action", "blender")


def test_conversation_manager_lazy_init_fast():
    from ice.conversation import ConversationManager

    t0 = time.perf_counter()
    cm = ConversationManager(lazy=True)
    elapsed = time.perf_counter() - t0
    assert elapsed < 1.0
    assert cm is not None


def test_provider_circuit_adaptive_timeout():
    from ice.provider_health import ProviderCircuit

    pc = ProviderCircuit(name="test-llm")
    base_to = pc.recommended_timeout(base_s=10.0, max_s=60.0)
    assert base_to >= 10.0

    # Simulate high-latency responses
    for _ in range(5):
        pc.record_latency(8000.0)
    high_to = pc.recommended_timeout(base_s=10.0, max_s=60.0)
    assert high_to > base_to
    assert high_to <= 60.0


# ---------------------------------------------------------------------------
# 3. Specialist Pre-Processor & Act Wiring (Gmail, Game Builder, Blender Anim)
# ---------------------------------------------------------------------------

def test_reason_routes_latest_gmail_email():
    from PIL import Image
    from ice.reason import decide

    img = Image.new("RGB", (64, 64))
    res = decide(screenshot=img, command="check my latest gmail email")
    assert res["action"] == "mcp_call"
    assert res["params"]["tool"] == "read_latest_message"


def test_reason_routes_small_game_builder():
    from PIL import Image
    from ice.reason import decide

    img = Image.new("RGB", (64, 64))
    res = decide(screenshot=img, command="make a small 2d snake game")
    assert res["action"] == "create_small_game"


def test_reason_routes_blender_animation():
    from PIL import Image
    from ice.reason import decide

    img = Image.new("RGB", (64, 64))
    res = decide(screenshot=img, command="create a 3d bouncing ball animation in blender")
    assert res["action"] == "run_blender_animation"


def test_act_handler_map_contains_game_and_animation():
    from ice.act import HANDLER_MAP

    assert "run_blender_animation" in HANDLER_MAP
    assert "create_small_game" in HANDLER_MAP
    assert "build_game" in HANDLER_MAP


# ---------------------------------------------------------------------------
# 4. TieredVerifier Real Outcome Evidence
# ---------------------------------------------------------------------------

def test_tiered_verifier_fails_on_error_output():
    from ice.kernel.verifier import TieredVerifier
    from ice.kernel.models import KernelAction, StateSnapshot, VerificationStatus

    v = TieredVerifier()
    act = KernelAction(action_type="open_app", params={"app_name": "notepad"})
    snap = StateSnapshot(active_window=None)
    res = v.verify(
        action=act,
        snapshot=snap,
        execution_success=True,
        execution_output={"success": False, "error": "Process failed to launch"},
    )
    assert res.status == VerificationStatus.FAIL
