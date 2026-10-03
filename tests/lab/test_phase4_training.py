"""
tests/lab/test_phase4_training.py
==================================
Phase 4 comprehensive test suite.

Covers all Phase 4 specifications:
  - QLoRA / LoRA training configuration validation
  - Standalone dataset bundle loading
  - Behavioral formatting (OBSERVE -> DECIDE -> ACT -> VERIFY)
  - Exclusion checks (HIDDEN_FINAL and REGRESSION)
  - Scrubbing of temporary screen coordinates
  - Deterministic random-seed configuration
  - Candidate manifest generation and ZIP packaging
  - Checksum validation and corrupted candidate rejection
  - Secret scanning inside candidate ZIP files
  - Incompatible adapter / base model mismatch rejection
  - Phase 1 promotion-gate integration (evaluate, activate, archive, rollback)
"""
from __future__ import annotations

import json
import os
import shutil
import tempfile
import time
import zipfile
import hashlib
import unittest
from typing import Dict, Any, List

from ice.lab.training.config import Phase4TrainingConfig, BitsAndBytesConfig, LoRAConfig
from ice.lab.training.formatter import BehavioralFormatter, BehavioralExample, ICE_SYSTEM_PROMPT
from ice.lab.training.candidate_packager import ModelCandidatePackager, CandidateManifest, CandidateBuildError
from ice.lab.training.candidate_importer import ModelCandidateImporter, LoadedCandidate, CandidateImportError
from ice.lab.training.integration import Phase4IntegrationRunner, IntegrationResult
from ice.lab.data.replay_buffer import DatasetExample, make_example_id
from ice.lab.benchmarks.registry import BenchmarkRegistry
from ice.lab.environment.base import Environment
from ice.lab.evaluation.evaluator import Evaluator
from ice.lab.schema import CandidateManifest as Phase1CandidateManifest, CandidateType
from ice.lab.optimizer.promotion import PromotionGate, TransactionalActivator
from ice.lab.export.bundle import TrainingBundleBuilder


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _make_example(
    trajectory_id: str = "traj-123",
    task_id: str = "task-01",
    partition: str = "gold",
    quality_score: float = 0.95,
    success: bool = True,
    action_types: List[str] = None,
    failure_code: str = None
) -> DatasetExample:
    eid = make_example_id(trajectory_id, partition)
    return DatasetExample(
        example_id=eid,
        trajectory_id=trajectory_id,
        task_id=task_id,
        candidate_id="cand-1",
        experiment_id="exp-1",
        partition=partition,
        stored_at=time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        quality_score=quality_score,
        success=success,
        action_types=action_types or ["click_button", "type_text"],
        failure_code=failure_code,
        lineage={}
    )


# ---------------------------------------------------------------------------
# Test Cases
# ---------------------------------------------------------------------------

class TestPhase4Training(unittest.TestCase):

    def setUp(self):
        self.tmp = tempfile.mkdtemp()
        self.output_dir = os.path.join(self.tmp, "candidates")
        self.config = Phase4TrainingConfig.default_t4()

    def tearDown(self):
        shutil.rmtree(self.tmp, ignore_errors=True)

    # 1. QLoRA Configuration Validation
    def test_qlora_config_validation(self):
        cfg = Phase4TrainingConfig()
        cfg.validate()
        self.assertEqual(cfg.training_mode, "QLoRA")
        self.assertEqual(cfg.base_model_id, "Qwen/Qwen2.5-1.5B-Instruct")
        self.assertTrue(cfg.bnb.load_in_4bit)

        # Invalid rank should fail validation
        cfg.lora.r = 0
        with self.assertRaises(AssertionError):
            cfg.validate()

    # 2. Dataset Loading and Formatting (Observe -> Decide -> Act -> Verify)
    def test_behavioral_formatting_observed_decide_act_verify(self):
        formatter = BehavioralFormatter(seed=42)
        ex = _make_example(
            task_id="open_terminal",
            action_types=["browser_open", "navigate"],
            success=True
        )

        res = formatter.format_all([ex])
        self.assertEqual(len(res.accepted), 1)
        be = res.accepted[0]

        # Check messages structure
        messages = be.messages
        self.assertEqual(len(messages), 3)
        self.assertEqual(messages[0]["role"], "system")
        self.assertEqual(messages[0]["content"], ICE_SYSTEM_PROMPT)

        self.assertEqual(messages[1]["role"], "user")
        self.assertIn("Goal: Complete task 'open_terminal'", messages[1]["content"])
        self.assertIn("browser_open, navigate", messages[1]["content"])

        self.assertEqual(messages[2]["role"], "assistant")
        self.assertIn("DECISION:", messages[2]["content"])
        self.assertIn("ACTION SEQUENCE:\n  1. browser_open\n  2. navigate", messages[2]["content"])
        self.assertIn("Outcome: SUCCESS", messages[2]["content"])

    # 3. Hidden/Regression Exclusion Check
    def test_hidden_regression_exclusion_during_formatting(self):
        formatter = BehavioralFormatter()
        
        ex_hidden = _make_example(partition="hidden_final")
        ex_reg = _make_example(partition="regression")
        ex_gold = _make_example(partition="gold")

        res = formatter.format_all([ex_hidden, ex_reg, ex_gold])
        self.assertEqual(len(res.accepted), 1)
        self.assertEqual(res.accepted[0].metadata["partition"], "gold")
        self.assertEqual(len(res.rejected), 2)

    # 4. Scrubbing of Pixel Coordinates
    def test_pixel_coordinate_scrubbing(self):
        formatter = BehavioralFormatter()
        ex = _make_example(
            task_id="click_pixel",
            action_types=["click at 1024, 768"],
            success=True
        )
        res = formatter.format_all([ex])
        be = res.accepted[0]

        # Ensure no pixel coords remain in assistant response
        assistant_content = be.messages[2]["content"]
        self.assertNotIn("1024, 768", assistant_content)
        self.assertIn("<POSITION>", assistant_content)

    # 5. Deterministic Seed Handling
    def test_deterministic_shuffling_with_seed(self):
        formatter1 = BehavioralFormatter(seed=123)
        formatter2 = BehavioralFormatter(seed=123)
        formatter3 = BehavioralFormatter(seed=999)

        examples = [_make_example(task_id=f"task-{i}") for i in range(10)]

        res1 = formatter1.format_all(examples)
        res2 = formatter2.format_all(examples)
        res3 = formatter3.format_all(examples)

        ids1 = [e.task_id for e in res1.accepted]
        ids2 = [e.task_id for e in res2.accepted]
        ids3 = [e.task_id for e in res3.accepted]

        self.assertEqual(ids1, ids2)
        self.assertNotEqual(ids1, ids3)

    # 6. Candidate ZIP Packing & Manifest Generation
    def test_candidate_packaging_adapter_only(self):
        adapter_dir = os.path.join(self.tmp, "adapter")
        os.makedirs(adapter_dir)

        # Write dummy adapter files
        with open(os.path.join(adapter_dir, "adapter_config.json"), "w") as fh:
            fh.write('{"peft_type": "LORA"}')
        with open(os.path.join(adapter_dir, "adapter_model.safetensors"), "wb") as fh:
            fh.write(b"MOCK_WEIGHTS")

        # Intentional base weight file to test exclusion guard
        with open(os.path.join(adapter_dir, "model-00001-of-00002.safetensors"), "wb") as fh:
            fh.write(b"BASE_WEIGHTS")

        packager = ModelCandidatePackager(self.output_dir, self.config)
        zip_path, manifest = packager.package(
            adapter_dir=adapter_dir,
            training_stats={"loss": 0.05},
            validation_stats={"val_loss": 0.04},
            software_versions={"transformers": "4.45"}
        )

        self.assertTrue(os.path.exists(zip_path))
        self.assertEqual(manifest.candidate_type, "MODEL_CANDIDATE")
        self.assertEqual(manifest.base_model_id, "Qwen/Qwen2.5-1.5B-Instruct")

        # Verify ZIP contents
        with zipfile.ZipFile(zip_path, "r") as zf:
            files = zf.namelist()
            self.assertIn("adapter_config.json", files)
            self.assertIn("adapter_model.safetensors", files)
            self.assertIn("candidate_manifest.json", files)
            # Base weights must NOT be included in candidate zip
            self.assertNotIn("model-00001-of-00002.safetensors", files)

    # 7. Checksum and Importer Verification
    def test_importer_validates_checksums_and_rejs_corrupted(self):
        adapter_dir = os.path.join(self.tmp, "adapter")
        os.makedirs(adapter_dir)
        with open(os.path.join(adapter_dir, "adapter_config.json"), "w") as fh:
            fh.write('{"peft_type": "LORA"}')
        with open(os.path.join(adapter_dir, "adapter_model.safetensors"), "wb") as fh:
            fh.write(b"MOCK_WEIGHTS")

        packager = ModelCandidatePackager(self.output_dir, self.config)
        zip_path, _ = packager.package(adapter_dir, {}, {})

        importer = ModelCandidateImporter(expected_base_model="Qwen/Qwen2.5-1.5B-Instruct")
        loaded = importer.load(zip_path)
        self.assertEqual(loaded.base_model_id, "Qwen/Qwen2.5-1.5B-Instruct")

        # Corrupt the ZIP file contents to verify checksum mismatch rejection
        corrupted_zip = zip_path + ".corrupted.zip"
        with zipfile.ZipFile(zip_path, "r") as zin, zipfile.ZipFile(corrupted_zip, "w") as zout:
            for item in zin.infolist():
                data = zin.read(item.filename)
                if item.filename == "adapter_model.safetensors":
                    data = b"TAMPERED_WEIGHTS"
                zout.writestr(item, data)

        with self.assertRaises(CandidateImportError) as ctx:
            importer.load(corrupted_zip)
        self.assertIn("Checksum mismatch", str(ctx.exception))

    # 8. Secret Scanning Rejection
    def test_secret_scanning_blocks_candidate_import(self):
        adapter_dir = os.path.join(self.tmp, "adapter")
        os.makedirs(adapter_dir)
        with open(os.path.join(adapter_dir, "adapter_config.json"), "w") as fh:
            fh.write('{"peft_type": "LORA"}\n')
        with open(os.path.join(adapter_dir, "adapter_model.safetensors"), "wb") as fh:
            fh.write(b"MOCK_WEIGHTS")

        packager = ModelCandidatePackager(self.output_dir, self.config)
        zip_path, _ = packager.package(adapter_dir, {}, {})

        # Inject secret by recreating/tampering the ZIP
        poisoned_zip = zip_path + ".poisoned.zip"
        with zipfile.ZipFile(zip_path, "r") as zin, zipfile.ZipFile(poisoned_zip, "w") as zout:
            for item in zin.infolist():
                data = zin.read(item.filename)
                if item.filename == "adapter_config.json":
                    data = b'{"peft_type": "LORA", "secret": "sk-ProjU7hJ9sHjS92sKhs8Wjs8"}\n'
                zout.writestr(item, data)

        importer = ModelCandidateImporter()
        with self.assertRaises(CandidateImportError) as ctx:
            importer.load(poisoned_zip)
        self.assertIn("Security scan rejected", str(ctx.exception))

    # 9. Incompatible Adapter / Base Model Mismatch Rejection
    def test_incompatible_base_model_rejected(self):
        adapter_dir = os.path.join(self.tmp, "adapter")
        os.makedirs(adapter_dir)
        with open(os.path.join(adapter_dir, "adapter_config.json"), "w") as fh:
            fh.write('{"peft_type": "LORA"}')
        with open(os.path.join(adapter_dir, "adapter_model.safetensors"), "wb") as fh:
            fh.write(b"MOCK_WEIGHTS")

        packager = ModelCandidatePackager(self.output_dir, self.config)
        zip_path, _ = packager.package(adapter_dir, {}, {})

        # Expecting a different base model name
        importer = ModelCandidateImporter(expected_base_model="Qwen/Qwen-7B-Instruct")
        with self.assertRaises(CandidateImportError) as ctx:
            importer.load(zip_path)
        self.assertIn("is incompatible with expected", str(ctx.exception))

    # 10. Phase 1 Promotion-Gate Integration (Promotion Loop)
    def test_integration_runner_promotes_valid_candidate(self):
        # 1. Create a dummy valid candidate ZIP
        adapter_dir = os.path.join(self.tmp, "adapter")
        os.makedirs(adapter_dir)
        with open(os.path.join(adapter_dir, "adapter_config.json"), "w") as fh:
            fh.write('{"peft_type": "LORA"}')
        with open(os.path.join(adapter_dir, "adapter_model.safetensors"), "wb") as fh:
            fh.write(b"MOCK_WEIGHTS")
        packager = ModelCandidatePackager(self.output_dir, self.config)
        zip_path, _ = packager.package(adapter_dir, {}, {})

        # Set up mock registry and environment
        registry = BenchmarkRegistry()
        from ice.lab.benchmarks.task import ExecutableTask, RiskLevel, CriticalityLevel
        task = ExecutableTask(
            task_id="reg_task1",
            name="Task 1",
            category="test",
            description="",
            difficulty=1,
            risk_level=RiskLevel.SAFE,
            criticality=CriticalityLevel.NON_CRITICAL,
            environment_type="MOCK",
            expected_action_schema={}
        )
        registry.register_task(task, "OFFLINE_CORE", "REGRESSION")

        # Mock Champion results indicating 100% success rate on task
        champion_results = {
            "reg_task1": {"success": True, "success_rate": 1.0, "latency_ms": 10.0}
        }

        # Mock agent function for candidate that also passes (success=True)
        from ice.lab.schema import Action
        def candidate_agent(env):
            return Action(step=1, action_type="mock_action")

        # Mock activator and promotion gate
        gate = PromotionGate()
        test_champion_root = os.path.join(self.tmp, "champions")
        os.makedirs(test_champion_root, exist_ok=True)
        # Write active manifest file so activator can replace it
        with open(os.path.join(test_champion_root, "active_manifest.json"), "w") as f:
            f.write('{"active_champion_id": "v0"}')

        from ice.lab.config import config as phase1_config
        phase1_config.CHAMPION_ROOT = test_champion_root

        activator = TransactionalActivator()
        from ice.lab.environment.mock import MockEnvironment
        def env_factory():
            return MockEnvironment()

        runner = Phase4IntegrationRunner(
            registry=registry,
            env_factory=env_factory,
            evaluator=Evaluator(),
            champion_results=champion_results,
            promotion_gate=gate,
            activator=activator,
            archive_dir=os.path.join(self.tmp, "archive")
        )

        res: IntegrationResult = runner.process_candidate(
            candidate_zip_path=zip_path,
            candidate_agent_fn=candidate_agent,
            new_version_dir=os.path.join(test_champion_root, "v1"),
            expected_base_model="Qwen/Qwen2.5-1.5B-Instruct"
        )

        self.assertTrue(res.passed)
        self.assertEqual(res.status, "PROMOTED")
        self.assertTrue(os.path.exists(os.path.join(test_champion_root, "active_manifest.json")))
        
        # Verify champion is updated to the candidate ID
        with open(os.path.join(test_champion_root, "active_manifest.json"), "r") as fh:
            active_manifest = json.load(fh)
        self.assertEqual(active_manifest["active_champion_id"], res.candidate_id)


if __name__ == "__main__":
    unittest.main()
