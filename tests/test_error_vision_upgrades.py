"""
tests/test_error_vision_upgrades.py
===================================
Comprehensive tests for Phase 10 Error Recovery Intelligence & Vision Upgrades:
- Error Classifier & Hint Routing
- Persistent Failure Store & PII Scrubbing
- Settle Detector (Pixel Difference Calculation)
- Temporal Vision (Multi-Frame Ring Buffer & Loop Detection)
- Scene Graph Builder (Spatial & Semantic Region Parsing)
- Recovery Waterfall Integration
"""

import uuid
import pytest
from PIL import Image
import numpy as np

from ice.error_classifier import classify_error, ErrorClass, STRATEGY_HINTS
from ice.kernel.failure_store import (
    log_failure,
    search_failures,
    mark_resolved,
    log_success,
    _scrub,
)
from ice.settle import pixel_diff_ratio
from ice.temporal_vision import TemporalVision
from ice.scene_graph import build_scene_graph, SceneGraph
from ice.recovery import RecoveryWaterfall, RecoveryResult
from ice.world_model import WorldState


# ─────────────────────────────────────────────────────────────────────────────
# 1. Error Classifier Tests
# ─────────────────────────────────────────────────────────────────────────────

def test_error_classifier_categories():
    # Network timeout
    res = classify_error(None, Exception("Connection timed out after 30000ms"), {"action": "click"})
    assert res == ErrorClass.NETWORK_TIMEOUT
    assert "retry_same" in STRATEGY_HINTS[res]

    # Permission denied
    res = classify_error(None, Exception("Administrator privilege required / access denied"), {"action": "click"})
    assert res == ErrorClass.PERMISSION_DENIED
    assert "ask_user" in STRATEGY_HINTS[res]

    # Loading spinner in OCR
    res = classify_error(None, None, {"action": "click"}, ocr_text="Please wait... loading data")
    assert res == ErrorClass.LOADING_TIMEOUT

    # Modal conflict
    res = classify_error(None, Exception("element is not interactable"), {"action": "type"})
    assert res == ErrorClass.STATE_CONFLICT

    # Default click fallback when no exception but verification failed
    res = classify_error(None, None, {"action": "click"}, verifier_reason="Button did not trigger change")
    assert res == ErrorClass.ELEMENT_NOT_FOUND


# ─────────────────────────────────────────────────────────────────────────────
# 2. Failure Store & PII Redaction Tests
# ─────────────────────────────────────────────────────────────────────────────

def test_pii_scrubbing():
    raw = "Send email to john.doe@company.com with pass: MySecret123! phone 9876543210 key nvapi-1234567890abcdef12345"
    scrubbed = _scrub(raw)
    assert "john.doe@company.com" not in scrubbed
    assert "[REDACTED_EMAIL]" in scrubbed
    assert "MySecret123!" not in scrubbed
    assert "[REDACTED_CRED]" in scrubbed
    assert "nvapi-" not in scrubbed
    assert "[REDACTED_KEY]" in scrubbed


def test_failure_store_lifecycle():
    task = f"Send annual financial spreadsheet report to manager {uuid.uuid4().hex[:6]}"
    action = {"action": "click", "params": {"x": 500, "y": 300}}

    # Log a failure
    log_failure(
        task_text=task,
        action=action,
        error_class="element_not_found",
        error_msg="Target button missing",
        app_name="Excel",
    )

    # Search before resolved
    results = search_failures(task, app_name="Excel")
    assert isinstance(results, list)

    # Mark resolved
    mark_resolved(task, strategy_used="scroll_reveal", resolved_action={"action": "scroll", "params": {"direction": "down"}})

    # Now search should find it!
    results = search_failures(task, app_name="Excel")
    assert len(results) > 0
    assert results[0]["resolved_by"] == "scroll_reveal"

    # Log success pattern
    log_success(task, [action, {"action": "click", "params": {"x": 500, "y": 350}}], app_name="Excel")


# ─────────────────────────────────────────────────────────────────────────────
# 3. Settle Pixel Diff Ratio Tests
# ─────────────────────────────────────────────────────────────────────────────

def test_settle_pixel_diff():
    # Two identical images -> diff == 0.0
    img1 = Image.new("RGB", (640, 360), color=(100, 100, 100))
    img2 = Image.new("RGB", (640, 360), color=(100, 100, 100))
    diff = pixel_diff_ratio(img1, img2)
    assert diff == 0.0

    # Completely inverted images -> diff == 1.0
    black = Image.new("RGB", (640, 360), color=(0, 0, 0))
    white = Image.new("RGB", (640, 360), color=(255, 255, 255))
    diff_extreme = pixel_diff_ratio(black, white)
    assert pytest.approx(diff_extreme, 0.01) == 1.0

    # Small difference (e.g. 5% change)
    arr = np.zeros((360, 640, 3), dtype=np.uint8)
    arr[:, :32, :] = 255  # 5% of width is white
    partial = Image.fromarray(arr)
    diff_part = pixel_diff_ratio(black, partial)
    assert 0.02 < diff_part < 0.10


# ─────────────────────────────────────────────────────────────────────────────
# 4. Temporal Vision Ring Buffer & Stuck Detection Tests
# ─────────────────────────────────────────────────────────────────────────────

def test_temporal_vision():
    tv = TemporalVision(capacity=5)
    img_a = Image.new("RGB", (320, 180), color=(50, 50, 50))
    img_b = Image.new("RGB", (320, 180), color=(150, 150, 150))

    # Push first frame
    tv.push(img_a, ocr_text="Ready", event="idle")
    assert tv.frame_count() == 1
    assert not tv.is_stuck()

    # Push different frame
    tv.push(img_b, ocr_text="Updated", event="click")
    assert tv.did_screen_change_after_action()

    # Push 3 identical frames -> triggers is_stuck()
    for _ in range(3):
        tv.push(img_b, ocr_text="Please wait... loading", event="wait")

    assert tv.is_stuck()
    assert tv.how_long_loading() >= 0.0

    summary = tv.summarize_for_llm()
    assert "STUCK" in summary
    assert "Loading" in summary


# ─────────────────────────────────────────────────────────────────────────────
# 5. Scene Graph Construction Tests
# ─────────────────────────────────────────────────────────────────────────────

def test_scene_graph():
    elements = [
        {"id": "btn_back", "label": "Back", "bbox": (10, 10, 40, 30), "type": "button"},
        {"id": "search_input", "label": "Search contacts...", "bbox": (250, 15, 200, 35), "type": "text_field"},
        {"id": "contact_item", "label": "John Doe", "bbox": (50, 200, 300, 40), "type": "button"},
        {"id": "send_btn", "label": "Send Message", "bbox": (500, 600, 100, 35), "type": "button"},
        {"id": "del_btn", "label": "Delete (disabled)", "bbox": (650, 600, 80, 35), "type": "button"},
    ]

    scene = build_scene_graph(elements, ocr_text="Contacts list - please wait", screen_w=1000, screen_h=800)

    # Loading detected from OCR text
    assert scene.loading is True

    # Toolbar region detection (y < 800 * 0.10 = 80)
    toolbar_labels = [e["label"] for e in scene.regions.get("toolbar", [])]
    assert "Back" in toolbar_labels
    assert "Search contacts..." in toolbar_labels

    # Disabled state detection
    assert scene.states.get("del_btn") == "disabled"

    # Interactable filtering
    interactables = scene.interactable_elements()
    interactable_ids = [e["id"] for e in interactables]
    assert "del_btn" not in interactable_ids
    assert "send_btn" in interactable_ids

    # LLM summary formatting
    summary = scene.to_llm_summary()
    assert "TOOLBAR" in summary
    assert "UI IS LOADING" in summary
    assert "del_btn: disabled" in summary


# ─────────────────────────────────────────────────────────────────────────────
# 6. Recovery Waterfall with Error Intelligence Integration
# ─────────────────────────────────────────────────────────────────────────────

def test_recovery_waterfall_reordering(monkeypatch):
    """Verify that RecoveryWaterfall prioritizes strategies based on error hints."""
    waterfall = RecoveryWaterfall()
    world = WorldState()

    unique_task = f"Unique Task Testing Reorder {uuid.uuid4().hex}"
    step_data = {
        "_error_msg": "Network timeout occurred while fetching remote resources",
        "action": "click",
        "expect_ocr": "Done",
    }
    failed_action = {"action": "click", "params": {"element_id": 5}}

    attempts = []

    def mock_strategy(name):
        def _fn(ws, fa, sd, cmd):
            attempts.append(name)
            return RecoveryResult(success=True, strategy_used=name)
        return _fn

    monkeypatch.setattr(waterfall, "_retry_same", mock_strategy("retry_same"))
    monkeypatch.setattr(waterfall, "_alternative_workflow", mock_strategy("alternative_workflow"))
    monkeypatch.setattr(waterfall, "_vision_redetect", mock_strategy("vision_redetect"))

    res = waterfall.recover(
        world_state=world,
        failed_action=failed_action,
        step_data=step_data,
        command=unique_task,
    )

    assert res.success is True
    # For NETWORK_TIMEOUT, STRATEGY_HINTS specifies ['retry_same', 'alternative_workflow', 'ask_user']
    assert attempts[0] == "retry_same"
