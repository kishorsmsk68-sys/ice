"""
tests/test_colab_bridge.py
==========================
Unit tests for ColabBridge automated training orchestration.
"""
from __future__ import annotations

import asyncio
import json
import os
import shutil
import sqlite3
import tempfile
import time
import unittest
import zipfile
from pathlib import Path
from unittest.mock import MagicMock, patch

from ice.lab.colab_bridge import (
    ColabBridge,
    ColabBridgeConfig,
    ColabTriggerResult,
    ReflectionAssessment,
    acheck_and_trigger_training,
    check_and_trigger_training,
    get_default_bridge,
    reset_default_bridge,
)
from ice.lab.data.replay_buffer import DatasetExample, ReplayBuffer, make_example_id


class TestColabBridge(unittest.TestCase):
    def setUp(self):
        reset_default_bridge()
        self.temp_dir = tempfile.mkdtemp(prefix="ice_colab_test_")
        self.db_path = Path(self.temp_dir) / "reflexion_memory.db"
        self.bundles_dir = Path(self.temp_dir) / "bundles"
        self.notebooks_dir = Path(self.temp_dir) / "notebooks"
        self.upload_dir = Path(self.temp_dir) / "upload"

        self.config = ColabBridgeConfig(
            reflection_db_path=self.db_path,
            bundles_dir=self.bundles_dir,
            notebooks_dir=self.notebooks_dir,
            upload_dir=str(self.upload_dir),
            failure_threshold=5,
            confidence_deficit_threshold=0.25,
            unhandled_intent_threshold=3,
            target_confidence=0.85,
            min_new_examples=5,
            github_repo="test-org/test-ice",
            github_branch="main",
        )
        self.bridge = ColabBridge(config=self.config)

    def tearDown(self):
        reset_default_bridge()
        shutil.rmtree(self.temp_dir, ignore_errors=True)

    def _init_db_with_lessons(self, lessons):
        """Helper to create and populate test reflexion SQLite table."""
        conn = sqlite3.connect(str(self.db_path))
        cur = conn.cursor()
        cur.execute("""
            CREATE TABLE IF NOT EXISTS lessons (
                id TEXT PRIMARY KEY,
                situation TEXT NOT NULL,
                failed_action TEXT NOT NULL,
                observed_outcome TEXT NOT NULL,
                lesson TEXT NOT NULL,
                evidence_count INTEGER DEFAULT 1,
                confidence REAL DEFAULT 0.5,
                created_at REAL,
                expires_at REAL
            )
        """)
        for item in lessons:
            cur.execute("""
                INSERT INTO lessons (id, situation, failed_action, observed_outcome, lesson,
                                     evidence_count, confidence, created_at, expires_at)
                VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)
            """, (
                item["id"],
                item["situation"],
                item.get("failed_action", "click"),
                item.get("observed_outcome", "failed"),
                item.get("lesson", "Be more careful"),
                item.get("evidence_count", 1),
                item.get("confidence", 0.5),
                item.get("created_at", time.time()),
                item.get("expires_at", time.time() + 86400),
            ))
        conn.commit()
        conn.close()

    def _make_sample_example(self, ex_id: str, partition: str = "gold") -> DatasetExample:
        stored_at = time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())
        return DatasetExample(
            example_id=ex_id,
            trajectory_id=f"traj_{ex_id}",
            task_id=f"task_{ex_id}",
            candidate_id="cand_test",
            experiment_id="exp_test",
            partition=partition,
            stored_at=stored_at,
            quality_score=0.92,
            success=True,
            action_types=["open_app", "click"],
            failure_code=None,
            lineage={"step": 1},
        )

    # ------------------------------------------------------------------
    # 1. Initialization and Status Reporting
    # ------------------------------------------------------------------

    def test_bridge_initialization_and_directories(self):
        self.assertTrue(self.bundles_dir.exists())
        self.assertTrue(self.notebooks_dir.exists())
        status = self.bridge.get_status()
        self.assertEqual(status["bridge_name"], "ColabBridge")
        self.assertEqual(status["total_triggers"], 0)
        self.assertIsNone(status["last_trigger"])
        self.assertFalse(status["should_trigger"])
        self.assertEqual(status["failure_streak"], 0)

    # ------------------------------------------------------------------
    # 2. Reflection Health Checks
    # ------------------------------------------------------------------

    def test_reflection_health_empty_db(self):
        assessment = self.bridge.check_reflection_health()
        self.assertEqual(assessment.total_lessons, 0)
        self.assertEqual(assessment.failure_streak, 0)
        self.assertEqual(assessment.unhandled_intents, 0)
        self.assertEqual(assessment.average_confidence, 1.0)
        self.assertEqual(assessment.confidence_deficit, 0.0)
        self.assertFalse(assessment.should_trigger)
        self.assertEqual(len(assessment.trigger_reasons), 0)

    def test_reflection_health_failure_streak_trigger(self):
        # 1 lesson with evidence_count = 6 (exceeds threshold 5)
        self._init_db_with_lessons([{
            "id": "les_streak_1",
            "situation": "Open Calculator",
            "failed_action": "click",
            "observed_outcome": "button not found",
            "lesson": "Wait for calc window to load",
            "evidence_count": 6,
            "confidence": 0.8,
        }])
        assessment = self.bridge.check_reflection_health()
        self.assertTrue(assessment.should_trigger)
        self.assertEqual(assessment.failure_streak, 6)
        self.assertTrue(any("Failure streak" in r for r in assessment.trigger_reasons))

    def test_reflection_health_confidence_deficit_trigger(self):
        # Lessons with low confidence (0.4), so deficit = 0.85 - 0.4 = 0.45 >= 0.25 threshold
        self._init_db_with_lessons([
            {
                "id": f"les_conf_{i}",
                "situation": f"Situation {i}",
                "failed_action": "click",
                "observed_outcome": "uncertain result",
                "lesson": f"Review step {i}",
                "evidence_count": 1,
                "confidence": 0.40,
            }
            for i in range(3)
        ])
        assessment = self.bridge.check_reflection_health()
        self.assertTrue(assessment.should_trigger)
        self.assertGreaterEqual(assessment.confidence_deficit, 0.25)
        self.assertTrue(any("Confidence deficit" in r for r in assessment.trigger_reasons))

    def test_reflection_health_unhandled_intent_trigger(self):
        # 4 unhandled intent lessons (exceeds threshold 3)
        self._init_db_with_lessons([
            {
                "id": f"les_unhandled_{i}",
                "situation": f"Play Spotify song {i}",
                "failed_action": "unhandled_intent",
                "observed_outcome": "Unknown action requested",
                "lesson": "Spotify skill required",
                "evidence_count": 1,
                "confidence": 0.35,
            }
            for i in range(4)
        ])
        assessment = self.bridge.check_reflection_health()
        self.assertTrue(assessment.should_trigger)
        self.assertGreaterEqual(assessment.unhandled_intents, 3)
        self.assertTrue(any("Unhandled intents" in r for r in assessment.trigger_reasons))

    def test_in_memory_failure_and_unhandled_recording(self):
        # Check in-memory streak tracking without database writes
        for _ in range(5):
            self.bridge.record_failure("Calc failed", "click", "timeout")
        assessment = self.bridge.check_reflection_health()
        self.assertTrue(assessment.should_trigger)
        self.assertEqual(assessment.failure_streak, 5)

        # Success decays streak
        self.bridge.record_success()
        assessment2 = self.bridge.check_reflection_health()
        self.assertEqual(assessment2.failure_streak, 4)

        # Record in-memory unhandled intents
        for i in range(3):
            self.bridge.record_unhandled_intent(f"whatsapp_video_{i}", "Skill not installed")
        assessment3 = self.bridge.check_reflection_health()
        self.assertTrue(assessment3.should_trigger)
        self.assertGreaterEqual(assessment3.unhandled_intents, 3)

        # Reset streaks
        self.bridge.reset_streaks()
        assessment4 = self.bridge.check_reflection_health()
        self.assertEqual(assessment4.failure_streak, 0)
        self.assertEqual(assessment4.unhandled_intents, 0)

    # ------------------------------------------------------------------
    # 3. Bundle Packaging & Triggers
    # ------------------------------------------------------------------

    def test_check_and_trigger_thresholds_not_met(self):
        result = self.bridge.check_and_trigger_training(min_new_examples=5, force=False)
        self.assertFalse(result.triggered)
        self.assertIn("thresholds not met", result.reason)
        self.assertIsNone(result.bundle_path)

    def test_check_and_trigger_insufficient_examples(self):
        # Cause trigger with failure streak, but require min_new_examples=10 with only 2 available
        self.bridge.record_failure("test", "act", "fail")
        self.bridge.record_failure("test", "act", "fail")
        self.bridge.record_failure("test", "act", "fail")
        self.bridge.record_failure("test", "act", "fail")
        self.bridge.record_failure("test", "act", "fail")

        provided_examples = [
            self._make_sample_example("ex1"),
            self._make_sample_example("ex2"),
        ]
        result = self.bridge.check_and_trigger_training(
            min_new_examples=10,
            force=False,
            examples=provided_examples,
        )
        self.assertFalse(result.triggered)
        self.assertIn("Insufficient examples", result.reason)
        self.assertEqual(result.example_count, 2)

    def test_check_and_trigger_training_success_with_reflection_synthesis(self):
        # Insert 6 lessons into reflection DB to trigger failure streak and provide synthesis data
        lessons = [
            {
                "id": f"les_synth_{i}",
                "situation": f"Situation for step {i}",
                "failed_action": f"action_{i}",
                "observed_outcome": "Verification failed",
                "lesson": f"Correct way to perform step {i}",
                "evidence_count": 6 if i == 0 else 1,
                "confidence": 0.5,
            }
            for i in range(6)
        ]
        self._init_db_with_lessons(lessons)

        result = self.bridge.check_and_trigger_training(min_new_examples=5)
        self.assertTrue(result.triggered)
        self.assertIsNotNone(result.bundle_path)
        self.assertTrue(os.path.exists(result.bundle_path))

        # Check bundle ZIP contents
        with zipfile.ZipFile(result.bundle_path, "r") as zf:
            namelist = zf.namelist()
            self.assertIn("dataset.jsonl", namelist)
            self.assertIn("manifest.json", namelist)
            self.assertIn("schema.json", namelist)
            self.assertIn("stats.json", namelist)

            manifest_content = json.loads(zf.read("manifest.json").decode("utf-8"))
            self.assertGreaterEqual(manifest_content["dataset_example_count"], 5)
            self.assertTrue(len(manifest_content["bundle_sha256"]) > 10)

        # Check Colab Notebook generated
        self.assertIsNotNone(result.notebook_path)
        self.assertTrue(os.path.exists(result.notebook_path))
        with open(result.notebook_path, "r", encoding="utf-8") as f:
            nb_json = json.load(f)
            self.assertIn("cells", nb_json)
            self.assertGreater(len(nb_json["cells"]), 0)

        # Check Colab launch badge links
        self.assertIn("https://colab.research.google.com/github/test-org/test-ice/blob/main/", result.colab_badge_url)
        self.assertIn("[![Open In Colab]", result.colab_badge_markdown)
        self.assertIn("<a href=", result.colab_badge_html)

        # Check Uploaded/Export payload
        self.assertIsNotNone(result.uploaded_path)
        self.assertTrue(os.path.exists(result.uploaded_path))
        self.assertTrue((self.upload_dir / "latest_manifest.json").exists())

        # Check status updated
        status = self.bridge.get_status()
        self.assertEqual(status["total_triggers"], 1)
        self.assertIsNotNone(status["last_trigger"])

    def test_check_and_trigger_training_with_replay_buffer(self):
        # Create a real ReplayBuffer with 5 gold examples
        replay_root = Path(self.temp_dir) / "replay_data"
        buf = ReplayBuffer(str(replay_root))
        for i in range(5):
            buf.add(self._make_sample_example(f"buf_ex_{i}", partition="gold"))

        bridge = ColabBridge(
            config=self.config,
            replay_buffer=buf,
        )

        # Force trigger
        result = bridge.check_and_trigger_training(min_new_examples=5, force=True)
        self.assertTrue(result.triggered)
        self.assertEqual(result.example_count, 5)
        self.assertTrue(os.path.exists(result.bundle_path))

    def test_force_trigger(self):
        examples = [self._make_sample_example(f"force_ex_{i}") for i in range(5)]
        result = self.bridge.check_and_trigger_training(
            min_new_examples=5,
            force=True,
            examples=examples,
        )
        self.assertTrue(result.triggered)
        self.assertEqual(result.example_count, 5)
        self.assertIn("force", result.reason.lower())

    # ------------------------------------------------------------------
    # 4. Colab Badge & Webhook Trigger
    # ------------------------------------------------------------------

    def test_colab_badge_generation_options(self):
        badge = self.bridge.generate_colab_badge("ice_notebook.ipynb")
        self.assertEqual(
            badge["target_url"],
            "https://colab.research.google.com/github/test-org/test-ice/blob/main/ice_notebook.ipynb"
        )
        self.assertIn("https://colab.research.google.com/assets/colab-badge.svg", badge["markdown"])

        # Custom repo and branch
        badge2 = self.bridge.generate_colab_badge(
            "train.ipynb",
            repo="custom-user/custom-repo",
            branch="v2",
        )
        self.assertEqual(
            badge2["target_url"],
            "https://colab.research.google.com/github/custom-user/custom-repo/blob/v2/train.ipynb"
        )

        # Custom direct URL
        badge3 = self.bridge.generate_colab_badge(
            "train.ipynb",
            custom_url="https://colab.research.google.com/drive/12345ABC",
        )
        self.assertEqual(badge3["target_url"], "https://colab.research.google.com/drive/12345ABC")

    @patch("urllib.request.urlopen")
    def test_webhook_trigger_success_and_failure(self, mock_urlopen):
        # Configure webhook
        self.config.webhook_url = "https://example.com/api/training-webhook"
        self.config.webhook_secret = "test-secret-key"

        # Mock successful HTTP 200
        mock_response = MagicMock()
        mock_response.status = 200
        mock_urlopen.return_value.__enter__.return_value = mock_response

        payload = {"event": "test"}
        success, code, err = self.bridge.trigger_webhook(payload)
        self.assertTrue(success)
        self.assertEqual(code, 200)
        self.assertIsNone(err)

        # Mock exception
        mock_urlopen.side_effect = Exception("Connection refused")
        success2, code2, err2 = self.bridge.trigger_webhook(payload)
        self.assertFalse(success2)
        self.assertIn("Connection refused", err2)

    # ------------------------------------------------------------------
    # 5. Programmatic API (Sync & Async)
    # ------------------------------------------------------------------

    def test_module_level_check_and_trigger_training(self):
        examples = [self._make_sample_example(f"mod_ex_{i}") for i in range(5)]
        result = check_and_trigger_training(
            min_new_examples=5,
            force=True,
            examples=examples,
            config=self.config,
        )
        self.assertTrue(result.triggered)
        self.assertEqual(result.example_count, 5)

    def test_async_check_and_trigger_training(self):
        examples = [self._make_sample_example(f"async_ex_{i}") for i in range(5)]

        async def run_async_test():
            return await acheck_and_trigger_training(
                min_new_examples=5,
                force=True,
                examples=examples,
                config=self.config,
            )

        result = asyncio.run(run_async_test())
        self.assertTrue(result.triggered)
        self.assertEqual(result.example_count, 5)
        self.assertTrue(os.path.exists(result.bundle_path))


if __name__ == "__main__":
    unittest.main()
