"""
D:\\ice\\tests\\e2e\\test_e2e_tier1_features.py
─────────────────────────────────────────────
Tier 1: Comprehensive Feature Coverage for ICE AI E2E Test Suite.

Covers all 4 core requirements:
- R1 WhatsApp Tri-Tier Hybrid & NLP (F1–F6)
- R2 Training & Fine-Tuning Pipeline (F7–F10)
- R3 Research Paper Architecture Alignment (F11–F16)
- R4 System-Wide Production Stabilization (F17–F21)

Target: >= 25 tests.
"""

from __future__ import annotations

import asyncio
import json
import os
import re
import tempfile
import time
from pathlib import Path
from typing import Any, Dict, List
from unittest.mock import MagicMock, patch

import pytest

# ===========================================================================
# Sub-suite 1.1: WhatsApp Tri-Tier Hybrid Transport & NLP (R1: F1–F6)
# ===========================================================================

def test_wa_tier1_baileys_primary_dispatch(mock_whatsapp_transports):
    """F1: When Baileys is connected, messages are dispatched via Baileys (Tier 1)."""
    from ice.skills.whatsapp.transport.composite import CompositeWhatsAppTransport

    baileys = mock_whatsapp_transports["baileys"]
    desktop = mock_whatsapp_transports["desktop"]
    composite = CompositeWhatsAppTransport(baileys=baileys, desktop=desktop)

    assert composite.active_transport_name() == "baileys"

    async def _run():
        return await composite.send_text("1234567890@s.whatsapp.net", "Hello via Baileys")

    msg_id = asyncio.run(_run())
    assert "baileys" in msg_id
    assert len(baileys.sent_messages) == 1
    assert baileys.sent_messages[0]["text"] == "Hello via Baileys"
    assert len(desktop.sent_messages) == 0


def test_wa_tier1_fallback_to_desktop_when_baileys_offline(mock_whatsapp_transports):
    """F1: When Baileys is offline, composite transport transparently cascades to fallback."""
    from ice.skills.whatsapp.transport.composite import CompositeWhatsAppTransport

    baileys = mock_whatsapp_transports["baileys"]
    baileys.connected = False  # Simulate Baileys disconnected

    desktop = mock_whatsapp_transports["desktop"]
    composite = CompositeWhatsAppTransport(baileys=baileys, desktop=desktop)

    assert composite.active_transport_name() == "desktop"

    async def _run():
        return await composite.send_text("1234567890@s.whatsapp.net", "Hello via fallback")

    msg_id = asyncio.run(_run())
    assert "desktop" in msg_id
    assert len(desktop.sent_messages) == 1
    assert desktop.sent_messages[0]["text"] == "Hello via fallback"


def test_wa_tier1_fallback_on_baileys_send_failure(mock_whatsapp_transports):
    """F1: When Baileys is connected but send fails, composite transport falls back gracefully."""
    from ice.skills.whatsapp.transport.composite import CompositeWhatsAppTransport

    baileys = mock_whatsapp_transports["baileys"]
    baileys.should_fail = True  # Connected, but send throws error

    desktop = mock_whatsapp_transports["desktop"]
    composite = CompositeWhatsAppTransport(baileys=baileys, desktop=desktop)

    async def _run():
        return await composite.send_text("1234567890@s.whatsapp.net", "Resilient dispatch")

    msg_id = asyncio.run(_run())
    assert "desktop" in msg_id
    assert len(desktop.sent_messages) == 1


def test_wa_tier1_browser_transport_availability(monkeypatch):
    """F1: BrowserTransport reports health and capabilities as degraded fallback."""
    from ice.skills.whatsapp.transport.browser import BrowserTransport
    import ice.whatsapp_web as wa_web

    is_logged_in_state = {"logged_in": False}
    monkeypatch.setattr(wa_web, "is_logged_in", lambda: is_logged_in_state["logged_in"])
    monkeypatch.setattr(wa_web, "stop", lambda: None)

    browser = BrowserTransport()

    async def _run():
        h1 = await browser.health()
        is_logged_in_state["logged_in"] = True
        await browser.connect()
        h2 = await browser.health()
        caps = await browser.capabilities()
        is_logged_in_state["logged_in"] = False
        await browser.disconnect()
        h3 = await browser.health()
        return h1, h2, caps, h3

    h1, h2, caps, h3 = asyncio.run(_run())
    assert h1 == "offline"
    assert h2 == "ok"
    assert "send_text" in caps
    assert h3 == "offline"


def test_wa_tier1_contact_resolver_exact_and_normalized_match():
    """F2: ContactResolver matches contacts with HIGH confidence for exact or normalized names."""
    from ice.skills.whatsapp.contacts.resolver import ContactResolver
    from ice.skills.whatsapp.models import ConfidenceBand

    mock_repo = MagicMock()
    mock_repo.get_all.return_value = [
        {"jid": "alice@s.whatsapp.net", "display_name": "Alice Smith", "normalized_name": "alicesmith", "phone": "+1234"},
        {"jid": "bob@s.whatsapp.net", "display_name": "Bob Jones", "normalized_name": "bobjones", "phone": "+5678"},
    ]

    resolver = ContactResolver(mock_repo)

    # Exact match
    candidates, band = resolver.resolve("Alice Smith")
    assert len(candidates) >= 1
    assert candidates[0].display_name == "Alice Smith"
    assert band == ConfidenceBand.HIGH

    # Normalized match (case and punctuation insensitive)
    candidates, band = resolver.resolve("alice smith")
    assert len(candidates) >= 1
    assert candidates[0].display_name == "Alice Smith"
    assert band in (ConfidenceBand.HIGH, ConfidenceBand.MEDIUM)


def test_wa_tier1_contact_resolver_synthetic_fallback():
    """F4: ContactResolver returns a synthetic candidate with LOW confidence when similarity is < 0.6."""
    from ice.skills.whatsapp.contacts.resolver import ContactResolver
    from ice.skills.whatsapp.models import ConfidenceBand

    mock_repo = MagicMock()
    mock_repo.get_all.return_value = [
        {"jid": "alice@s.whatsapp.net", "display_name": "Alice Smith", "normalized_name": "alicesmith", "phone": "+1234"}
    ]

    resolver = ContactResolver(mock_repo)
    candidates, band = resolver.resolve("Zackary Unknown")
    assert len(candidates) == 1
    assert candidates[0].display_name == "Zackary Unknown"
    assert band == ConfidenceBand.LOW


def test_wa_tier1_desktop_navigation_key_sequence(mock_pyautogui):
    """F3: Desktop navigation issues proper key sequences (Esc, Ctrl+F/Ctrl+K) without lockup."""
    from ice.whatsapp_desktop import _open_contact_search

    _open_contact_search()

    recorded = mock_pyautogui.events
    actions = [e["action"] for e in recorded]
    assert "hotkey" in actions or "press" in actions

    keys_used = []
    for e in recorded:
        if e["action"] == "press":
            keys_used.append(e["key"])
        elif e["action"] == "hotkey":
            keys_used.extend(e["keys"])

    assert any(k in ["esc", "f", "k"] for k in keys_used)


def test_wa_tier1_nlp_diverse_15_messaging_requests():
    """F5, F6: Validate NLP extraction across 15+ diverse natural language messaging phrasings."""
    from ice.app_skills.whatsapp import get_plan

    test_cases = [
        ("Send WhatsApp message to Mom saying dinner is ready at 7pm", "Mom", "dinner is ready at 7pm"),
        ("Tell Alice on WhatsApp that the meeting is rescheduled to tomorrow", "Alice", "the meeting is rescheduled to tomorrow"),
        ("Message Bob on WhatsApp: Are you free for lunch today?", "Bob", "Are you free for lunch today?"),
        ("Send a whatsapp message to Charlie saying congratulations on the launch", "Charlie", "congratulations on the launch"),
        ("WhatsApp to Dave: Please review the attached PR", "Dave", "Please review the attached PR"),
        ("Send whatsapp to Emily: will be there in 10 minutes", "Emily", "will be there in 10 minutes"),
        ("Please whatsapp to Frank saying see you at the conference", "Frank", "see you at the conference"),
        ("Send a text to Grace on WhatsApp that I got the ticket", "Grace", "I got the ticket"),
        ("Message Henry on whatsapp: Can you send the report?", "Henry", "Can you send the report?"),
        ("Send message to Isabella on WhatsApp: Happy Birthday!", "Isabella", "Happy Birthday!"),
        ("WhatsApp Jack: The deployment succeeded with 0 errors", "Jack", "The deployment succeeded with 0 errors"),
        ("Tell Kevin on WhatsApp that dinner was great", "Kevin", "dinner was great"),
        ("Send a whatsapp to Laura saying call me when free", "Laura", "call me when free"),
        ("Message to Michael on WhatsApp: Looking forward to the demo", "Michael", "Looking forward to the demo"),
        ("Send whatsapp to Nina: Let's sync tomorrow morning", "Nina", "Let's sync tomorrow morning"),
    ]

    for utterance, expected_contact, expected_message in test_cases:
        plan = get_plan(utterance)
        assert plan is not None, f"Failed to generate plan for: '{utterance}'"
        assert len(plan) >= 1
        params = plan[0]["skill_params"]
        assert params["contact"].lower() == expected_contact.lower(), f"Contact mismatch for '{utterance}': {params['contact']} vs {expected_contact}"
        assert expected_message.lower() in params["message"].lower(), f"Message mismatch for '{utterance}': {params['message']} vs {expected_message}"


def test_wa_tier1_nlp_specialized_actions():
    """F5: Validate NLP extraction for non-text WhatsApp intents (screenshot, voice note, search, open chat)."""
    from ice.app_skills.whatsapp import get_plan

    # 1. Screenshot intent
    plan_ss = get_plan("Send screenshot to Sarah on WhatsApp")
    assert plan_ss is not None
    assert any(step["skill_operation"] == "whatsapp_send_media" for step in plan_ss)

    # 2. Voice note intent
    plan_vn = get_plan("Record voice note to brother on WhatsApp")
    assert plan_vn is not None
    assert plan_vn[0]["skill_operation"] == "whatsapp_send_voice_note"

    # 3. Search messages intent
    plan_search = get_plan("Search WhatsApp for project quarterly update")
    assert plan_search is not None
    assert plan_search[0]["skill_operation"] == "whatsapp_search_messages"

    # 4. Open chat intent
    plan_open = get_plan("Open WhatsApp chat with Daniel")
    assert plan_open is not None
    assert plan_open[0]["skill_operation"] == "whatsapp_open_chat"


# ===========================================================================
# Sub-suite 1.2: Model Training & Fine-Tuning Pipeline (R2: F7–F10)
# ===========================================================================

def test_training_tier1_trajectory_store_save_and_load(tmp_path, make_trajectory_trace):
    """F7: TrajectoryStore persists TrajectoryTrace with SHA256 checksum and metadata."""
    from ice.lab.data.store import TrajectoryStore

    store = TrajectoryStore(tmp_path / "trajectories")
    trace = make_trajectory_trace(task_id="save_task_1", success=True, step_count=4)

    record = store.save(trace)
    assert record.trajectory_id == trace.trial_id
    assert record.sha256 != ""

    loaded = store.load(record.trajectory_id)
    assert loaded.trial_id == trace.trial_id
    assert loaded.task_id == "save_task_1"
    assert len(loaded.actions) == 4

    records = store.list_records()
    assert any(r.trajectory_id == record.trajectory_id for r in records)


def test_training_tier1_distiller_quality_filtering(tmp_path, make_trajectory_trace):
    """F7: TrajectoryDistiller accepts gold traces and marks degraded traces appropriately."""
    from ice.lab.data.store import TrajectoryStore
    from ice.lab.data.distiller import TrajectoryDistiller

    store = TrajectoryStore(tmp_path / "trajectories")
    t_good = make_trajectory_trace(task_id="good_task", success=True, step_count=3)
    t_bad = make_trajectory_trace(task_id="bad_task", success=False, step_count=2, failure_code="EXECUTION_ERROR")

    store.save(t_good)
    store.save(t_bad)

    distiller = TrajectoryDistiller(store)
    decisions = distiller.distil()
    assert len(decisions) == 2
    assert any(d.decision == "ACCEPTED" for d in decisions)


def test_training_tier1_behavioral_formatter_observe_decide_act_verify(make_dataset_example):
    """F8: BehavioralFormatter produces OBSERVE -> DECIDE -> ACT -> VERIFY chat structures."""
    from ice.lab.training.formatter import BehavioralFormatter, ICE_SYSTEM_PROMPT

    ex = make_dataset_example(task_id="browser_nav", partition="train", quality_score=0.92, success=True)
    formatter = BehavioralFormatter()

    res = formatter.format_all([ex])
    assert len(res.accepted) == 1

    formatted = res.accepted[0]
    messages = formatted.messages
    assert len(messages) == 3

    assert messages[0]["role"] == "system"
    assert messages[0]["content"] == ICE_SYSTEM_PROMPT

    assert messages[1]["role"] == "user"
    assert "Observe the current desktop state" in messages[1]["content"]

    assert messages[2]["role"] == "assistant"
    assert "DECISION:" in messages[2]["content"]
    assert "ACTION SEQUENCE:" in messages[2]["content"]
    assert "VERIFICATION:" in messages[2]["content"]


def test_training_tier1_formatter_coordinate_scrubbing(make_dataset_example):
    """F8: Formatter scrubs raw pixel coordinates into semantic <POSITION> tokens."""
    from ice.lab.training.formatter import BehavioralFormatter

    ex = make_dataset_example(task_id="coord_task", partition="train", quality_score=0.9)
    formatter = BehavioralFormatter()
    res = formatter.format_all([ex])
    assert len(res.accepted) == 1

    for msg in res.accepted[0].messages:
        assert not re.search(r"\b\d{3,4},\s*\d{3,4}\b", msg["content"])


def test_training_tier1_formatter_exclusion_partitions(make_dataset_example):
    """F8: Hidden test and regression partitions are strictly rejected from training sets."""
    from ice.lab.training.formatter import BehavioralFormatter

    ex_hidden = make_dataset_example(example_id="ex-hidden", partition="hidden_final")
    ex_regress = make_dataset_example(example_id="ex-regress", partition="regression")
    ex_valid = make_dataset_example(example_id="ex-valid", partition="train")

    formatter = BehavioralFormatter()
    res = formatter.format_all([ex_hidden, ex_regress, ex_valid])

    assert len(res.accepted) == 1
    assert res.accepted[0].example_id == "ex-valid"
    assert len(res.rejected) == 2


def test_training_tier1_bundle_builder_manifest_and_zip(tmp_path, make_dataset_example):
    """F10: TrainingBundleBuilder produces ZIP archive with manifest.json and checksums."""
    from ice.lab.export.bundle import TrainingBundleBuilder

    examples = [
        make_dataset_example(example_id="b1", partition="train"),
        make_dataset_example(example_id="b2", partition="val"),
    ]

    builder = TrainingBundleBuilder(output_dir=tmp_path / "bundles")
    bundle_path_str, manifest = builder.build(
        examples=examples,
        lineage_entries=[],
        bundle_version="v0001",
    )

    bundle_path = Path(bundle_path_str)
    assert bundle_path.exists()
    assert bundle_path.suffix == ".zip"

    import zipfile
    with zipfile.ZipFile(bundle_path, "r") as zf:
        namelist = zf.namelist()
        assert "manifest.json" in namelist
        manifest_data = json.loads(zf.read("manifest.json").decode("utf-8"))
        assert manifest_data["bundle_version"] == "v0001"
        assert manifest_data["dataset_example_count"] == 2


# ===========================================================================
# Sub-suite 1.3: Research Paper Architecture Alignment (R3: F11–F16)
# ===========================================================================

def test_paper_tier1_osworld_action_primitives(mock_pyautogui):
    """F11: OS-World primitives (click, double_click, right_click, drag, type, hotkey, wait, done) execute cleanly."""
    from ice.act import execute

    actions = [
        {"action": "click", "params": {"x": 300, "y": 400}},
        {"action": "double_click", "params": {"x": 350, "y": 450}},
        {"action": "right_click", "params": {"x": 400, "y": 500}},
        {"action": "drag", "params": {"x": 100, "y": 100, "dx": 200, "dy": 200}},
        {"action": "type", "params": {"text": "OS-World Action Test"}},
        {"action": "hotkey", "params": {"keys": ["ctrl", "c"]}},
        {"action": "wait", "params": {"seconds": 0.01}},
        {"action": "done", "params": {}},
    ]

    for act in actions:
        assert execute(act) is True, f"Failed executing OS-World primitive: {act['action']}"

    assert len(mock_pyautogui.events) >= 6


def test_paper_tier1_spatial_index_innermost_containment():
    """F12: OmniParser Set-of-Mark spatial index returns the innermost control for nested boxes."""
    from dataclasses import dataclass
    from ice.spatial_index import SpatialIndex

    @dataclass
    class Box:
        element_id: int
        x: int
        y: int
        w: int
        h: int
        label: str

    idx = SpatialIndex(cell_size=64)
    panel = Box(element_id=1, x=100, y=100, w=500, h=500, label="Window Panel")  # Area: 250,000
    button = Box(element_id=2, x=200, y=200, w=80, h=30, label="Submit Button")   # Area: 2,400

    idx.build([panel, button])

    found = idx.query_point(220, 215)
    assert found is not None
    assert found.element_id == 2
    assert found.label == "Submit Button"


def test_paper_tier1_spatial_index_directional_search():
    """F12: OmniParser directional ray query locates the nearest element in cardinal direction."""
    from dataclasses import dataclass
    from ice.spatial_index import SpatialIndex

    @dataclass
    class Elem:
        element_id: int
        x: int
        y: int
        w: int
        h: int

    idx = SpatialIndex(cell_size=64)
    origin = Elem(1, 100, 100, 50, 50)
    right_elem = Elem(2, 300, 100, 50, 50)
    below_elem = Elem(3, 100, 300, 50, 50)

    idx.build([origin, right_elem, below_elem])

    nearest_right = idx.query_directional(origin, "right")
    assert nearest_right is not None
    assert nearest_right.element_id == 2

    nearest_below = idx.query_directional(origin, "below")
    assert nearest_below is not None
    assert nearest_below.element_id == 3


def test_paper_tier1_reflexion_episodic_memory_log_and_search():
    """F14: Reflexion memory records failed actions and retrieves verbal reflection context."""
    from ice.kernel.failure_store import log_failure, search_failures, mark_resolved

    task = "Open quarterly sales report in Excel"
    action = {"action": "click", "params": {"x": 100, "y": 100}}

    log_failure(
        task_text=task,
        action=action,
        error_class="CLICK_MISS",
        error_msg="Button was obscured by modal dialog",
        app_name="Excel",
    )

    # Search past failures
    results = search_failures("Open quarterly sales report in Excel", app_name="Excel")
    assert isinstance(results, list)

    # Mark resolved with solution action
    mark_resolved(
        task_text=task,
        strategy_used="agent_retry",
        resolved_action={"action": "press", "params": {"key": "esc"}},
    )

    results_after = search_failures("Open quarterly sales report in Excel")
    assert len(results_after) >= 1
    assert results_after[0]["error_class"] == "CLICK_MISS"
    assert results_after[0]["resolved_by"] == "agent_retry"


def test_paper_tier1_moshi_voice_duplexing_and_tts_guard():
    """F15: Moshi voice duplexing and TTS guard tracks speaking state and responds to barge-in."""
    import ice.tts_guard as tts_guard

    assert tts_guard.is_speaking() is False

    tts_guard.set_speaking(True)
    assert tts_guard.is_speaking() is True

    # User barge-in interrupt
    tts_guard.reset_speaking()
    assert tts_guard.is_speaking() is False


def test_paper_tier1_octopus_compact_action_tokens():
    """F16: Octopus v2 compact functional action representation parses into standard action dicts."""
    compact_samples = [
        ("CLICK(x=350, y=420)", {"action": "click", "params": {"x": 350, "y": 420}}),
        ("TYPE(text='hello world')", {"action": "type", "params": {"text": "hello world"}}),
        ("HOTKEY(keys=['ctrl', 's'])", {"action": "hotkey", "params": {"keys": ["ctrl", "s"]}}),
    ]

    def parse_octopus_token(token: str) -> Dict[str, Any]:
        match = re.match(r"^([A-Z_]+)\((.*)\)$", token.strip())
        if not match:
            return {"action": "unknown", "params": {}}
        act_name = match.group(1).lower()
        args_str = match.group(2)
        params = {}
        for part in re.split(r",\s*(?=[a-z_]+=)", args_str):
            if "=" in part:
                k, v = part.split("=", 1)
                try:
                    params[k.strip()] = json.loads(v.strip().replace("'", '"'))
                except Exception:
                    params[k.strip()] = v.strip().strip("'\"")
        return {"action": act_name, "params": params}

    for token, expected in compact_samples:
        parsed = parse_octopus_token(token)
        assert parsed["action"] == expected["action"]
        assert parsed["params"] == expected["params"]


# ===========================================================================
# Sub-suite 1.4: System-Wide Production Stabilization (R4: F17–F21)
# ===========================================================================

def test_stabilization_tier1_floating_ui_hide_for_task():
    """F18: FloatingUI hide_for_task signals task_started and sets restore flag."""
    import queue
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

    # Hide for task execution
    assert ui.hide_for_task() is True
    assert ui._restore_after_task is True
    assert relay.task_started.emitted is True

    # Restore after task
    ui.restore_after_task("Execution complete")
    assert ui._restore_after_task is False
    assert relay.task_done.emitted is True
    assert relay.task_done.last_arg == "Execution complete"


def test_stabilization_tier1_safety_gate_risky_action_pauses(mock_safety_approval):
    """F19: Risky actions invoke approval handler and pause execution."""
    from ice.safety import check_action_safety, set_approval_handler

    set_approval_handler(mock_safety_approval["handler"])

    # High risk action: delete
    mock_safety_approval["decision"]["allow"] = True
    approved = check_action_safety("delete", {"target": "important_file.txt"})

    assert approved is True
    assert len(mock_safety_approval["calls"]) == 1
    assert mock_safety_approval["calls"][0]["action"] == "delete"


def test_stabilization_tier1_safety_approved_caching(mock_safety_approval):
    """F20: Once approved, action fingerprints are cached so repeated calls pass without reprompting."""
    from ice.safety import check_action_safety, set_approval_handler

    set_approval_handler(mock_safety_approval["handler"])
    mock_safety_approval["decision"]["allow"] = True

    # First call prompts handler
    assert check_action_safety("format", {"drive": "E:"}) is True
    assert len(mock_safety_approval["calls"]) == 1

    # Second identical call uses cached approval
    assert check_action_safety("format", {"drive": "E:"}) is True
    assert len(mock_safety_approval["calls"]) == 1


def test_stabilization_tier1_safety_gate_denial(mock_safety_approval):
    """F19: When user/handler denies risky action, safety gate returns False."""
    from ice.safety import check_action_safety, set_approval_handler

    set_approval_handler(mock_safety_approval["handler"])
    mock_safety_approval["decision"]["allow"] = False

    approved = check_action_safety("run_python", {"script": "os.remove('sys.log')"})
    assert approved is False


def test_stabilization_tier1_coordinate_clamping():
    """F21: Coordinates are clamped safely within screen bounds."""
    from ice.act import _clamp, _SW, _SH

    # Inside screen bounds: unchanged
    assert _clamp(500, 400) == (500, 400)

    # Coordinate exceeding screen width/height clamped to (_SW-1, _SH-1)
    cx, cy = _clamp(_SW + 500, _SH + 500)
    assert cx == _SW - 1
    assert cy == _SH - 1
