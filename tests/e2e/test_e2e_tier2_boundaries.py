"""
D:\\ice\\tests\\e2e\\test_e2e_tier2_boundaries.py
───────────────────────────────────────────────
Tier 2: Boundary Value Analysis & Stress Testing for ICE AI E2E Test Suite.

Covers edge cases, extreme inputs, stress conditions, and error recovery:
- WhatsApp Extreme Payloads & Error Paths
- Training Pipeline Zero-Step, Corrupted & Secret-Tainted Datasets
- Perception & Spatial Grid Boundary Geometry (Zero bbox, negative coords, empty grids)
- Safety Gate Exception Resilience & SQL Injection Hardening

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
# Sub-suite 2.1: WhatsApp Boundaries & Malformed Payloads
# ===========================================================================

def test_wa_boundary_empty_message_handling(mock_whatsapp_transports):
    """B1: Empty or whitespace-only messages are handled or safely rejected without hanging."""
    from ice.skills.whatsapp.transport.composite import CompositeWhatsAppTransport

    baileys = mock_whatsapp_transports["baileys"]
    composite = CompositeWhatsAppTransport(baileys=baileys)

    async def _run():
        return await composite.send_text("123@s.whatsapp.net", "")

    # Transport should send empty string without exception or fail cleanly
    msg_id = asyncio.run(_run())
    assert msg_id is not None
    assert baileys.sent_messages[0]["text"] == ""


def test_wa_boundary_10k_char_message_handling(mock_whatsapp_transports):
    """B2: Massive 10,000-character text payload dispatches without buffer overflow or truncation crash."""
    from ice.skills.whatsapp.transport.composite import CompositeWhatsAppTransport

    baileys = mock_whatsapp_transports["baileys"]
    composite = CompositeWhatsAppTransport(baileys=baileys)

    huge_payload = "A" * 10000

    async def _run():
        return await composite.send_text("123@s.whatsapp.net", huge_payload)

    msg_id = asyncio.run(_run())
    assert msg_id is not None
    assert len(baileys.sent_messages[0]["text"]) == 10000


def test_wa_boundary_emoji_and_surrogate_pairs(mock_whatsapp_transports):
    """B3: Messages containing surrogate pairs, emojis, and RTL unicode are preserved with full fidelity."""
    from ice.skills.whatsapp.transport.composite import CompositeWhatsAppTransport

    baileys = mock_whatsapp_transports["baileys"]
    composite = CompositeWhatsAppTransport(baileys=baileys)

    unicode_payload = "🚀 Test 👍 🎉 مرحبا بالعالم שלום עולם 💯"

    async def _run():
        return await composite.send_text("123@s.whatsapp.net", unicode_payload)

    msg_id = asyncio.run(_run())
    assert msg_id is not None
    assert baileys.sent_messages[0]["text"] == unicode_payload


def test_wa_boundary_all_transports_offline_raises(mock_whatsapp_transports):
    """B4: When all transports in cascade are disconnected or offline, dispatch raises cleanly without unhandled crash."""
    from ice.skills.whatsapp.transport.composite import CompositeWhatsAppTransport

    baileys = mock_whatsapp_transports["baileys"]
    baileys.connected = False

    desktop = mock_whatsapp_transports["desktop"]
    desktop.connected = False  # Both tiers offline

    composite = CompositeWhatsAppTransport(baileys=baileys, desktop=desktop)

    async def _run():
        return await composite.send_text("123@s.whatsapp.net", "Will fail")

    with pytest.raises(Exception) as exc_info:
        asyncio.run(_run())
    assert "failed" in str(exc_info.value).lower() or "offline" in str(exc_info.value).lower()


def test_wa_boundary_missing_media_file(mock_whatsapp_transports):
    """B5: Attempting to send a non-existent media file path raises typed exception without crashing."""
    from ice.skills.whatsapp.transport.composite import CompositeWhatsAppTransport

    baileys = mock_whatsapp_transports["baileys"]
    baileys.should_fail = True

    desktop = mock_whatsapp_transports["desktop"]
    desktop.should_fail = True

    composite = CompositeWhatsAppTransport(baileys=baileys, desktop=desktop)

    async def _run():
        return await composite.send_media("123@s.whatsapp.net", "C:/nonexistent/image.png")

    with pytest.raises(Exception) as exc_info:
        asyncio.run(_run())
    assert "failed" in str(exc_info.value).lower()


def test_wa_boundary_contact_resolver_empty_query():
    """B6: ContactResolver with empty query string returns fallback cleanly without IndexError."""
    from ice.skills.whatsapp.contacts.resolver import ContactResolver
    from ice.skills.whatsapp.models import ConfidenceBand

    mock_repo = MagicMock()
    mock_repo.get_all.return_value = [
        {"jid": "alice@s.whatsapp.net", "display_name": "Alice", "normalized_name": "alice"}
    ]

    resolver = ContactResolver(mock_repo)
    candidates, band = resolver.resolve("")
    assert len(candidates) == 1
    assert band == ConfidenceBand.LOW


def test_wa_boundary_contact_resolver_empty_repository():
    """B7: ContactResolver against an empty database returns synthetic candidate with HIGH fallback."""
    from ice.skills.whatsapp.contacts.resolver import ContactResolver
    from ice.skills.whatsapp.models import ConfidenceBand

    mock_repo = MagicMock()
    mock_repo.get_all.return_value = []

    resolver = ContactResolver(mock_repo)
    candidates, band = resolver.resolve("NewContact")
    assert len(candidates) == 1
    assert candidates[0].display_name == "NewContact"
    assert band == ConfidenceBand.HIGH


# ===========================================================================
# Sub-suite 2.2: Training Data Boundaries & Stress
# ===========================================================================

def test_training_boundary_zero_step_trajectory(tmp_path, make_trajectory_trace):
    """B8: TrajectoryTrace with zero action steps persists and loads without division-by-zero."""
    from ice.lab.data.store import TrajectoryStore

    store = TrajectoryStore(tmp_path / "trajectories")
    zero_step_trace = make_trajectory_trace(task_id="empty_task", step_count=0)

    rec = store.save(zero_step_trace)
    assert rec.trajectory_id == zero_step_trace.trial_id

    loaded = store.load(rec.trajectory_id)
    assert len(loaded.actions) == 0
    assert len(loaded.tool_calls) == 0


def test_training_boundary_corrupted_json_trajectory(tmp_path, make_trajectory_trace):
    """B9: Corrupted JSON file in trajectory store raises TrajectoryCorrupted on load."""
    from ice.lab.data.store import TrajectoryStore, TrajectoryCorrupted

    store_dir = tmp_path / "trajectories"
    store = TrajectoryStore(store_dir)
    trace = make_trajectory_trace(task_id="corrupted_task")
    rec = store.save(trace)

    # Corrupt the file on disk
    filepath = store._traj_dir / rec.filename
    filepath.write_text("{ this is corrupted invalid json }}}", encoding="utf-8")

    with pytest.raises(TrajectoryCorrupted):
        store.load(rec.trajectory_id)


def test_training_boundary_duplicate_trajectory_id(tmp_path, make_trajectory_trace):
    """B10: Saving a duplicate trajectory ID raises TrajectoryAlreadyExists (immutability)."""
    from ice.lab.data.store import TrajectoryStore, TrajectoryAlreadyExists

    store = TrajectoryStore(tmp_path / "trajectories")
    trace = make_trajectory_trace(task_id="dup_task")

    store.save(trace)
    with pytest.raises(TrajectoryAlreadyExists):
        store.save(trace)


def test_training_boundary_all_negative_examples_filtered(make_dataset_example):
    """B11: When all examples are failures and exclude_negative=True, result is 0 accepted and 100% rejected."""
    from ice.lab.training.formatter import BehavioralFormatter

    neg1 = make_dataset_example(example_id="n1", success=False, quality_score=0.4)
    neg2 = make_dataset_example(example_id="n2", success=False, quality_score=0.5)

    formatter = BehavioralFormatter(exclude_negative=True)
    res = formatter.format_all([neg1, neg2])

    assert len(res.accepted) == 0
    assert len(res.rejected) == 2
    assert res.acceptance_rate == 0.0


def test_training_boundary_secret_scanner_detection():
    """B12: SecretScanner detects and flags credentials, API keys, and bearer tokens."""
    from ice.lab.export.scanner import SecretScanner

    scanner = SecretScanner()

    # Clean text
    clean_res = scanner.scan_text("Normal user command: click on the submit button")
    assert clean_res.clean is True

    # OpenAI style API key
    openai_res = scanner.scan_text("Authorization: Bearer sk-1234567890abcdef1234567890abcdef")
    assert openai_res.clean is False
    assert len(openai_res.findings) >= 1

    # AWS style access key
    aws_res = scanner.scan_text("AWS_ACCESS_KEY_ID = AKIAIOSFODNN7EXAMPLE")
    assert aws_res.clean is False


def test_training_boundary_secret_in_bundle_raises(tmp_path, make_dataset_example):
    """B13: TrainingBundleBuilder rejects bundles containing leaked secrets in example metadata."""
    from ice.lab.export.bundle import TrainingBundleBuilder, BundleBuildError

    bad_example = make_dataset_example(
        example_id="tainted-ex",
        task_id="open_cloud",
        action_types=["type: sk-1234567890abcdef1234567890abcdef"],
    )

    builder = TrainingBundleBuilder(output_dir=tmp_path / "bundles")
    with pytest.raises(BundleBuildError) as exc_info:
        builder.build(examples=[bad_example], lineage_entries=[])
    assert "secret" in str(exc_info.value).lower()


def test_training_boundary_forbidden_partition_bundle_raises(tmp_path, make_dataset_example):
    """B14: TrainingBundleBuilder rejects bundles containing hidden_final partition examples."""
    from ice.lab.export.bundle import TrainingBundleBuilder, BundleBuildError

    hidden_example = make_dataset_example(
        example_id="hidden-leak",
        partition="hidden_final",
    )

    builder = TrainingBundleBuilder(output_dir=tmp_path / "bundles")
    with pytest.raises(BundleBuildError) as exc_info:
        builder.build(examples=[hidden_example], lineage_entries=[])
    assert "leakage" in str(exc_info.value).lower() or "hidden" in str(exc_info.value).lower()


def test_training_boundary_corrupted_checksum_detected(tmp_path, make_dataset_example):
    """B15: BundleVerifier detects tampered files where contents do not match manifest checksums."""
    import zipfile
    from ice.lab.export.bundle import TrainingBundleBuilder
    from ice.lab.export.verifier import BundleVerifier

    builder = TrainingBundleBuilder(output_dir=tmp_path / "bundles")
    examples = [make_dataset_example(example_id="v1", partition="train")]
    zip_path_str, manifest = builder.build(examples=examples, lineage_entries=[])

    # Tamper with the zip by replacing dataset.jsonl with corrupted bytes
    tampered_zip = tmp_path / "bundles" / "tampered.zip"
    with zipfile.ZipFile(zip_path_str, "r") as zin:
        with zipfile.ZipFile(tampered_zip, "w") as zout:
            for item in zin.infolist():
                if item.filename == "dataset.jsonl":
                    zout.writestr(item, b'{"tampered": true}\n')
                else:
                    zout.writestr(item, zin.read(item.filename))

    verifier = BundleVerifier()
    res = verifier.verify(str(tampered_zip))
    assert res.passed is False
    assert any("CHECKSUM_MISMATCH" in f for f in res.failures)


# ===========================================================================
# Sub-suite 2.3: Perception, SpatialIndex & Action Boundaries
# ===========================================================================

def test_spatial_boundary_empty_grid():
    """B16: Querying an empty SpatialIndex returns None for point and empty list for KNN/rect."""
    from ice.spatial_index import SpatialIndex

    idx = SpatialIndex(cell_size=64)
    assert idx.query_point(100, 100) is None
    assert idx.query_rect(0, 0, 500, 500) == []
    assert idx.query_knn(100, 100, k=5) == []
    assert idx.count == 0


def test_spatial_boundary_zero_size_bbox():
    """B17: Elements with zero width/height (w=0, h=0) are indexed and queried without ZeroDivisionError."""
    from ice.spatial_index import SpatialIndex

    idx = SpatialIndex(cell_size=64)
    degenerate_element = {"element_id": 99, "x": 100, "y": 100, "w": 0, "h": 0}
    idx.build([degenerate_element])

    # Exact point match
    found = idx.query_point(100, 100)
    assert found is not None
    assert found["element_id"] == 99

    # Point outside
    assert idx.query_point(101, 101) is None


def test_spatial_boundary_negative_coordinates():
    """B18: Elements positioned in negative coordinate space (e.g. left secondary monitor) index safely."""
    from ice.spatial_index import SpatialIndex

    idx = SpatialIndex(cell_size=64)
    sec_monitor_elem = {"element_id": 101, "x": -1920, "y": 0, "w": 200, "h": 100}
    idx.build([sec_monitor_elem])

    found = idx.query_point(-1800, 50)
    assert found is not None
    assert found["element_id"] == 101


def test_spatial_boundary_directional_opposite():
    """B19: Directional query for an element positioned 180 degrees opposite returns None."""
    from ice.spatial_index import SpatialIndex

    idx = SpatialIndex(cell_size=64)
    origin = {"element_id": 1, "x": 500, "y": 500, "w": 50, "h": 50}
    left_elem = {"element_id": 2, "x": 200, "y": 500, "w": 50, "h": 50}
    idx.build([origin, left_elem])

    # Search to the RIGHT when the element is to the LEFT
    assert idx.query_directional(origin, "right") is None
    # Search to the LEFT must find it
    found = idx.query_directional(origin, "left")
    assert found is not None
    assert found["element_id"] == 2


def test_act_boundary_extreme_coords_clamped():
    """B20: Actions with extreme coordinates (e.g. 999999, 999999) are safely clamped without PyAutoGUI errors."""
    from ice.act import _clamp, _SW, _SH

    cx, cy = _clamp(999999, 999999)
    assert 1 <= cx <= _SW - 1
    assert 1 <= cy <= _SH - 1


def test_act_boundary_negative_coords_clamped():
    """B21: Actions with negative coordinates are clamped to minimum valid screen coordinates."""
    from ice.act import _clamp, _SW, _SH

    cx, cy = _clamp(-500, -200)
    assert cx >= 0
    assert cy >= 0


def test_act_boundary_unknown_action_returns_false():
    """B22: Dispatching an unrecognized action name returns False gracefully without raising unhandled crash."""
    from ice.act import execute

    res = execute({"action": "unknown_action_xyz_12345", "params": {}})
    assert res is False


def test_act_boundary_missing_params_defaults_cleanly():
    """B23: Action dicts missing the 'params' key default to empty dict and execute safely."""
    from ice.act import execute

    res = execute({"action": "done"})
    assert res is True


# ===========================================================================
# Sub-suite 2.4: System, Safety, Voice & Storage Boundaries
# ===========================================================================

def test_safety_boundary_empty_fingerprint(mock_safety_approval):
    """B24: Safety check on benign actions without params returns True without prompting."""
    from ice.safety import check_action_safety, set_approval_handler

    set_approval_handler(mock_safety_approval["handler"])
    assert check_action_safety("wait", {}) is True
    assert len(mock_safety_approval["calls"]) == 0


def test_safety_boundary_approval_handler_exception_denies():
    """B25: When the approval handler raises an unexpected exception, safety denies action by default."""
    from ice.safety import check_action_safety, set_approval_handler

    def _broken_handler(action, params, reason):
        raise RuntimeError("Simulated UI crash inside approval dialog")

    set_approval_handler(_broken_handler)
    # High risk action
    approved = check_action_safety("delete", {"file": "critical.bin"})
    assert approved is False  # Fails closed for security


def test_voice_boundary_rapid_tts_guard_toggle():
    """B26: Rapid consecutive toggling of TTS speaking state maintains thread-safety and consistent state."""
    import ice.tts_guard as tts_guard

    for _ in range(50):
        tts_guard.set_speaking(True)
        assert tts_guard.is_speaking() is True
        tts_guard.reset_speaking()
        assert tts_guard.is_speaking() is False


def test_failure_store_sql_injection_resilience():
    """B27: SQL injection strings and control characters in task_text are safely escaped and queried."""
    from ice.kernel.failure_store import log_failure, search_failures

    injection_task = "'; DROP TABLE failures; SELECT * FROM users WHERE '1'='1"
    log_failure(
        task_text=injection_task,
        action={"action": "click", "params": {"x": 10, "y": 10}},
        error_class="SQL_INJECTION_PROBE",
        error_msg="Testing parameterized query safety",
    )

    results = search_failures("DROP TABLE failures")
    assert isinstance(results, list)


def test_failure_store_large_error_msg_scrubbed():
    """B28: Massive error messages containing PII (emails, phone numbers) are scrubbed and stored safely."""
    from ice.kernel.failure_store import log_failure, _get_db

    large_pii_msg = "Error occurred for user test@example.com with phone +1-555-123-4567. " * 100
    log_failure(
        task_text="Process customer verification",
        action={"action": "type", "params": {"text": "verify"}},
        error_class="PII_ERROR",
        error_msg=large_pii_msg,
    )

    with _get_db() as con:
        row = con.execute("SELECT error_msg FROM failures WHERE error_class = 'PII_ERROR'").fetchone()
        assert row is not None
        assert "test@example.com" not in row["error_msg"]
