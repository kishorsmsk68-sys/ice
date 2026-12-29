"""
tests/test_training_pipeline.py
===============================
Comprehensive test suite verifying Milestone 2:
Features 7 to 10 (Trajectory Recording, Multi-Schema Formatter,
Completion-Only Loss Masking, and Standalone Training Pipeline).
"""
from __future__ import annotations

import json
import os
import shutil
import tempfile
import time
import unittest
import zipfile
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, List

import torch

from ice.lab.data import (
    TrajectoryAlreadyExists,
    TrajectoryDistiller,
    TrajectoryQualityScorer,
    TrajectoryRecord,
    TrajectoryRecorder,
    TrajectoryStore,
)
from ice.lab.data.replay_buffer import DatasetExample
from ice.lab.schema import (
    Action,
    ActionResult,
    ObservationSnapshot,
    TrajectoryMetrics,
    TrajectoryTrace,
)
from ice.lab.training.colab_train import (
    CompletionOnlyDataCollator,
    StandaloneBehavioralFormatter,
    StandaloneBundleImporter,
    _run_mock_training,
)
from ice.lab.training.formatter import (
    BehavioralExample,
    BehavioralFormatter,
    FormattingResult,
    ICE_SYSTEM_PROMPT,
    ICE_WFC_SYSTEM_PROMPT,
    OPENAI_TOOL_DEFINITIONS,
    MultiSchemaFormatter,
    SchemaExportFormat,
    export_dataset,
    format_to_target_schema,
    scrub_coordinates,
)
from train_sample_pipeline import (
    build_training_bundle_zip,
    generate_synthetic_wfc_records,
    run_pipeline,
)


# ===========================================================================
# 1. Trajectory Recording Infrastructure Tests (Feature 7)
# ===========================================================================

class TestTrajectoryRecording(unittest.TestCase):
    def setUp(self):
        self.temp_dir = tempfile.mkdtemp(prefix="ice_test_traj_")
        self.store = TrajectoryStore(self.temp_dir)
        self.recorder = TrajectoryRecorder(store=self.store)

    def tearDown(self):
        shutil.rmtree(self.temp_dir, ignore_errors=True)

    def test_recorder_start_and_finish_trace(self):
        self.assertFalse(self.recorder.is_recording)
        self.recorder.start_trace(
            task_id="task_whatsapp_send",
            prompt="Send hello to Alice on WhatsApp",
        )
        self.assertTrue(self.recorder.is_recording)
        self.assertIsNotNone(self.recorder.current_trace)

        # Finish trace
        saved_id = self.recorder.finish_trace(success=True, verified=True)
        self.assertIsNotNone(saved_id)
        self.assertFalse(self.recorder.is_recording)

        # Verify trace saved in store
        records = self.store.list_records()
        self.assertEqual(len(records), 1)
        self.assertEqual(records[0].trajectory_id, saved_id)
        self.assertEqual(records[0].task_id, "task_whatsapp_send")

    def test_recorder_records_ooda_steps(self):
        self.recorder.start_trace(task_id="task_calc", prompt="Open calculator")

        # Step 0: Open app
        obs_0 = ObservationSnapshot(step=0, active_window="Desktop", process="explorer.exe")
        act_0 = Action(step=0, action_type="open_app", parameters={"name": "calc"})
        res_0 = ActionResult(status="SUCCESS", message="Calculator launched")
        self.recorder.record_step(step=0, snapshot=obs_0, action=act_0, result=res_0)

        # Step 1: Click button
        obs_1 = ObservationSnapshot(step=1, active_window="Calculator", process="CalculatorApp.exe")
        act_1 = Action(step=1, action_type="click", parameters={"element_id": "btn_7"})
        res_1 = ActionResult(status="SUCCESS", message="Clicked 7")
        self.recorder.record_step(step=1, snapshot=obs_1, action=act_1, result=res_1)

        saved_id = self.recorder.finish_trace(success=True, verified=True)
        self.assertIsNotNone(saved_id)

        # Inspect saved file
        trace = self.store.load(saved_id)
        self.assertEqual(trace.task_id, "task_calc")
        self.assertEqual(len(trace.actions), 2)
        self.assertEqual(len(trace.tool_calls), 2)
        self.assertTrue(trace.result["success"])
        self.assertTrue(trace.result["verified"])
        self.assertEqual(trace.metrics.total_actions, 2)
        self.assertEqual(trace.metrics.invalid_actions, 0)

    def test_recorder_duck_typing_polymorphic_inputs(self):
        """Verifies recorder handles StateSnapshot, KernelAction, VerificationResult, and tuples."""
        self.recorder.start_trace(task_id="task_duck", prompt="Polymorphic input test")

        # Mock StateSnapshot
        @dataclass
        class MockStateSnapshot:
            active_window: Dict[str, Any]
            detected_elements: List[Dict[str, Any]]
            timestamp: float
            recent_observations: List[Any]

            def get_belief(self, key):
                return "edit_box" if key == "focused_control" else None

        # Mock KernelAction
        @dataclass
        class MockKernelAction:
            action_type: str
            params: Dict[str, Any]
            thought: str = "Must type message"
            risk_tier: Any = None
            origin: Any = None
            approval_token: Optional[str] = "token_123"

        # Mock VerificationResult
        class MockVerificationStatus:
            def __init__(self, value="PASS"):
                self.value = value

        class MockVerificationResult:
            def __init__(self):
                self.status = MockVerificationStatus("PASS")
                self.reason = "Text entry verified"
                self.tier = None
                self.confidence = 0.99

        snap = MockStateSnapshot(
            active_window={"title": "WhatsApp", "process": "WhatsApp.exe"},
            detected_elements=[{"role": "Edit", "name": "Type a message"}],
            timestamp=time.time(),
            recent_observations=[],
        )
        act = MockKernelAction(
            action_type="type",
            params={"text": "Hello world"},
            thought="Drafting WhatsApp message",
        )
        res = {
            "exec_success": True,
            "output": "Typed 11 chars",
            "verification": MockVerificationResult(),
        }

        self.recorder.record_step(step=0, snapshot=snap, action=act, result=res)
        saved_id = self.recorder.finish_trace(success=True, verified=True)

        trace = self.store.load(saved_id)
        self.assertEqual(len(trace.actions), 1)
        self.assertEqual(trace.actions[0].action_type, "type")
        self.assertEqual(trace.actions[0].parameters["text"], "Hello world")
        self.assertEqual(trace.actions[0].parameters["_thought"], "Drafting WhatsApp message")
        self.assertEqual(trace.tool_calls[0].status, "SUCCESS")

    def test_recorder_idempotency_and_fallback(self):
        self.recorder.start_trace(task_id="task_idemp", prompt="Test idempotency")
        self.recorder.record_step(
            0,
            {"active_window": "Test"},
            {"action_type": "open_app", "params": {"name": "app"}},
            (True, "OK"),
        )
        id1 = self.recorder.finish_trace(success=True, verified=True)
        # Calling finish_trace second time returns same ID without error
        id2 = self.recorder.finish_trace(success=True, verified=True)
        self.assertEqual(id1, id2)

    def test_recorded_trace_quality_scoring_and_distillation(self):
        self.recorder.start_trace(task_id="task_gold", prompt="High quality gold run")
        for i in range(2):
            self.recorder.record_step(
                i,
                {"active_window": "App"},
                {"action_type": "click", "params": {"x": 100, "y": 200}},
                (True, "Clicked"),
            )
        saved_id = self.recorder.finish_trace(success=True, verified=True)
        trace = self.store.load(saved_id)

        scorer = TrajectoryQualityScorer()
        qr = scorer.score(trace)
        self.assertFalse(qr.disqualified)
        self.assertGreaterEqual(qr.composite, 0.70)

        from ice.lab.data import ACCEPTED
        distiller = TrajectoryDistiller(store=self.store)
        decisions = distiller.distil()
        self.assertEqual(len(decisions), 1)
        self.assertEqual(decisions[0].decision, ACCEPTED)


# ===========================================================================
# 2. Multi-Schema Dataset Formatter Tests (Feature 8)
# ===========================================================================

class TestMultiSchemaDatasetFormatters(unittest.TestCase):
    def setUp(self):
        self.sample_wfc_decision = {
            "decision_summary": "Launching Chrome with ChatGPT in primary tab is the safest path.",
            "selected_alternative_id": "A",
            "alternatives": [
                {
                    "id": "A",
                    "strategy": "Launch Chrome with ChatGPT in primary tab",
                    "action": {"name": "open_app", "params": {"name": "chrome", "url": "https://chat.openai.com"}},
                    "confidence": 0.98,
                    "risk": "low",
                    "cost": "low",
                    "reversibility": "high",
                    "predicted_delta": "Process chrome.exe spawns with initial tab.",
                    "expected_evidence": "chrome.exe in process table.",
                    "rejection_reason": None,
                }
            ],
            "action": {"name": "open_app", "params": {"name": "chrome", "url": "https://chat.openai.com"}},
            "prediction": {
                "expected_world_delta": ["chrome.exe spawned."],
                "success_conditions": ["active_window_contains('ChatGPT')"],
                "failure_signals": ["process_crash"],
            },
            "goal_status": "in_progress",
            "expected_outcome": "Chrome process active with ChatGPT loaded.",
        }

        self.sample_record = {
            "messages": [
                {"role": "system", "content": ICE_WFC_SYSTEM_PROMPT},
                {"role": "user", "content": "GOAL: open chatgpt on chrome\nClick at 1280, 720"},
                {"role": "assistant", "content": json.dumps(self.sample_wfc_decision)},
            ],
            "metadata": {
                "example_id": "ex_001",
                "task_id": "task_browser",
                "quality_score": 0.95,
                "success": True,
            }
        }

    def test_export_chatml_wfc_v2_schema(self):
        res = format_to_target_schema(self.sample_record, SchemaExportFormat.CHATML_WFC_V2)
        self.assertIn("messages", res)
        self.assertIn("metadata", res)
        msgs = res["messages"]
        self.assertEqual(len(msgs), 3)
        self.assertEqual(msgs[0]["role"], "system")
        self.assertEqual(msgs[1]["role"], "user")
        self.assertEqual(msgs[2]["role"], "assistant")

        # Verify assistant content is valid JSON
        assistant_dict = json.loads(msgs[2]["content"])
        self.assertEqual(assistant_dict["selected_alternative_id"], "A")
        self.assertEqual(assistant_dict["action"]["name"], "open_app")

    def test_export_sharegpt_schema(self):
        res = format_to_target_schema(self.sample_record, SchemaExportFormat.SHAREGPT)
        self.assertIn("id", res)
        self.assertIn("conversations", res)
        convs = res["conversations"]
        self.assertEqual(len(convs), 3)
        self.assertEqual(convs[0]["from"], "system")
        self.assertEqual(convs[1]["from"], "human")
        self.assertEqual(convs[2]["from"], "gpt")
        self.assertIn("open_app", convs[2]["value"])

    def test_export_openai_tool_use_schema(self):
        res = format_to_target_schema(self.sample_record, SchemaExportFormat.OPENAI_TOOL_USE)
        self.assertIn("tools", res)
        self.assertIn("messages", res)
        self.assertEqual(len(res["tools"]), len(OPENAI_TOOL_DEFINITIONS))

        assistant_msg = res["messages"][2]
        self.assertEqual(assistant_msg["role"], "assistant")
        self.assertIn("tool_calls", assistant_msg)
        self.assertEqual(len(assistant_msg["tool_calls"]), 1)
        tc = assistant_msg["tool_calls"][0]
        self.assertEqual(tc["type"], "function")
        self.assertEqual(tc["function"]["name"], "open_app")
        args = json.loads(tc["function"]["arguments"])
        self.assertEqual(args["name"], "chrome")

    def test_export_openai_tool_use_batch_action_expansion(self):
        batch_decision = dict(self.sample_wfc_decision)
        batch_decision["action"] = {
            "name": "batch",
            "params": {
                "actions": [
                    {"action": "speak", "params": {"text": "Hello"}},
                    {"action": "click", "params": {"x": 100, "y": 200}},
                ]
            }
        }
        rec = dict(self.sample_record)
        rec["messages"] = [
            rec["messages"][0],
            rec["messages"][1],
            {"role": "assistant", "content": json.dumps(batch_decision)},
        ]
        res = format_to_target_schema(rec, SchemaExportFormat.OPENAI_TOOL_USE)
        tool_calls = res["messages"][2]["tool_calls"]
        self.assertEqual(len(tool_calls), 2)
        self.assertEqual(tool_calls[0]["function"]["name"], "speak")
        self.assertEqual(tool_calls[1]["function"]["name"], "click")

    def test_export_alpaca_schema(self):
        res = format_to_target_schema(self.sample_record, SchemaExportFormat.ALPACA)
        self.assertIn("instruction", res)
        self.assertIn("input", res)
        self.assertIn("output", res)
        self.assertIn("Goal: task_browser", res["instruction"])
        self.assertIn("open_app", res["output"])

    def test_export_huggingface_schema(self):
        res = format_to_target_schema(self.sample_record, SchemaExportFormat.HUGGINGFACE)
        required_keys = {
            "id", "episode_id", "step_index", "task_id", "system_prompt",
            "prompt", "completion", "action_name", "action_params",
            "goal_status", "quality_score", "is_terminal", "messages",
        }
        self.assertTrue(required_keys.issubset(set(res.keys())))
        self.assertEqual(res["action_name"], "open_app")
        self.assertEqual(res["quality_score"], 0.95)

    def test_coordinate_scrubbing(self):
        raw_text = "Click at 1920, 1080 to select button 100, 200"
        scrubbed = scrub_coordinates(raw_text)
        self.assertEqual(scrubbed, "Click at <POSITION> to select button <POSITION>")

        # Test within format_to_target_schema
        res = format_to_target_schema(self.sample_record, SchemaExportFormat.CHATML_WFC_V2, scrub_coords=True)
        user_msg = res["messages"][1]["content"]
        self.assertNotIn("1280, 720", user_msg)
        self.assertIn("<POSITION>", user_msg)

    def test_partition_exclusions_and_export_dataset_file(self):
        temp_dir = tempfile.mkdtemp(prefix="ice_export_test_")
        try:
            records = [
                # Accepted record
                {
                    "messages": [
                        {"role": "system", "content": "sys"},
                        {"role": "user", "content": "u1"},
                        {"role": "assistant", "content": json.dumps(self.sample_wfc_decision)},
                    ],
                    "metadata": {"partition": "gold", "quality_score": 1.0, "success": True},
                },
                # Excluded regression partition
                {
                    "messages": [
                        {"role": "system", "content": "sys"},
                        {"role": "user", "content": "u2"},
                        {"role": "assistant", "content": json.dumps(self.sample_wfc_decision)},
                    ],
                    "metadata": {"partition": "regression", "quality_score": 1.0, "success": True},
                },
                # Excluded zero quality
                {
                    "messages": [
                        {"role": "system", "content": "sys"},
                        {"role": "user", "content": "u3"},
                        {"role": "assistant", "content": json.dumps(self.sample_wfc_decision)},
                    ],
                    "metadata": {"partition": "gold", "quality_score": 0.0, "success": False},
                },
            ]

            out_path = Path(temp_dir) / "exported_sharegpt.jsonl"
            count = export_dataset(records, SchemaExportFormat.SHAREGPT, out_path)
            self.assertEqual(count, 1)

            # Verify file on disk
            with open(out_path, "r", encoding="utf-8") as f:
                lines = [json.loads(line) for line in f if line.strip()]
            self.assertEqual(len(lines), 1)
            self.assertIn("conversations", lines[0])

        finally:
            shutil.rmtree(temp_dir, ignore_errors=True)

    def test_backward_compatibility_behavioral_formatter(self):
        formatter = BehavioralFormatter(exclude_negative=False, seed=42)
        ex = DatasetExample(
            example_id="ex_test_legacy",
            trajectory_id="traj_1",
            task_id="task_calc",
            candidate_id="champ",
            experiment_id="exp_1",
            partition="gold",
            stored_at="2026-11-24T00:00:00Z",
            quality_score=0.9,
            success=True,
            action_types=["open_app", "click"],
            failure_code=None,
        )
        res = formatter.format_all([ex])
        self.assertEqual(len(res.accepted), 1)
        self.assertEqual(len(res.rejected), 0)
        be = res.accepted[0]
        self.assertIn("DECISION:", be.messages[2]["content"])
        self.assertIn("ACTION SEQUENCE:", be.messages[2]["content"])
        self.assertIn("Outcome: SUCCESS", be.messages[2]["content"])


# ===========================================================================
# 3. Completion-Only Training Loss Masking Tests (Feature 9)
# ===========================================================================

class DummyTokenizerForMasking:
    def __init__(self):
        self.pad_token_id = 0

    def encode(self, text: str, add_special_tokens: bool = False) -> List[int]:
        if "assistant\n" in text:
            return [151644, 77091, 198]
        if "user\n" in text:
            return [151644, 872, 198]
        return [1, 2, 3]


class TestCompletionOnlyLossMasking(unittest.TestCase):
    def setUp(self):
        self.tokenizer = DummyTokenizerForMasking()
        self.response_template = [151644, 77091, 198]
        self.collator = CompletionOnlyDataCollator(
            response_template=self.response_template,
            tokenizer=self.tokenizer,
            instruction_template=[151644, 872, 198],
            pad_to_multiple_of=8,
        )

    def test_collator_masks_prompt_with_minus_100_and_preserves_assistant(self):
        # Sequence: [user prompt: 1, 2, 3, resp_template: 151644, 77091, 198, completion: 42, 43, 44]
        input_ids = [1, 2, 3, 151644, 77091, 198, 42, 43, 44]
        batch = [{"input_ids": input_ids}]
        out = self.collator(batch)

        labels = out["labels"][0].tolist()
        padded_ids = out["input_ids"][0].tolist()

        # Prompt tokens (indices 0, 1, 2) and response template (indices 3, 4, 5) must be -100
        self.assertEqual(labels[:6], [-100, -100, -100, -100, -100, -100])

        # Assistant tokens (indices 6, 7, 8) must equal input_ids
        self.assertEqual(labels[6:9], [42, 43, 44])

        # Padded tokens (indices 9 to 15) must be -100
        self.assertEqual(labels[9:], [-100] * (len(labels) - 9))
        self.assertEqual(len(padded_ids) % 8, 0)

    def test_collator_multi_turn_alternation(self):
        # Turn 1: user (1) -> assistant (10, 11) -> Turn 2: user (2) -> assistant (20, 21)
        r_toks = self.response_template
        u_toks = [151644, 872, 198]

        seq = (
            [1] + r_toks + [10, 11] +
            u_toks + [2] + r_toks + [20, 21]
        )
        out = self.collator([{"input_ids": seq}])
        labels = out["labels"][0]

        # Assistant 1 (tokens 10, 11) must be preserved
        idx_ast1_start = 1 + len(r_toks)
        self.assertEqual(labels[idx_ast1_start : idx_ast1_start + 2].tolist(), [10, 11])

        # Intermediate user turn must be -100
        idx_u2_start = idx_ast1_start + 2
        len_u_turn = len(u_toks) + 1 + len(r_toks)
        self.assertEqual(labels[idx_u2_start : idx_u2_start + len_u_turn].tolist(), [-100] * len_u_turn)

        # Assistant 2 (tokens 20, 21) must be preserved
        idx_ast2_start = idx_u2_start + len_u_turn
        self.assertEqual(labels[idx_ast2_start : idx_ast2_start + 2].tolist(), [20, 21])


# ===========================================================================
# 4. Standalone Runner & Colab Execution Tests (Feature 10)
# ===========================================================================

class TestStandaloneTrainingRunner(unittest.TestCase):
    def setUp(self):
        self.temp_dir = tempfile.mkdtemp(prefix="ice_runner_test_")
        self.out_dir = Path(self.temp_dir) / "output"
        self.cand_dir = Path(self.temp_dir) / "candidate"

    def tearDown(self):
        shutil.rmtree(self.temp_dir, ignore_errors=True)

    def test_synthetic_wfc_generator_produces_valid_records(self):
        records = generate_synthetic_wfc_records(count=5)
        self.assertEqual(len(records), 5)
        for r in records:
            self.assertIn("messages", r)
            self.assertIn("metadata", r)
            # Verify assistant JSON
            decision = json.loads(r["messages"][2]["content"])
            self.assertIn("decision_summary", decision)
            self.assertIn("action", decision)
            self.assertIn("alternatives", decision)

    def test_standalone_runner_mock_execution(self):
        result = run_pipeline(
            mode="mock",
            output_dir=str(self.out_dir),
            candidate_dir=str(self.cand_dir),
            epochs=1,
            seed=42,
        )
        self.assertEqual(result["status"], "SUCCESS")
        self.assertTrue(os.path.exists(result["candidate_zip"]))

        # Verify candidate ZIP structure
        with zipfile.ZipFile(result["candidate_zip"], "r") as zf:
            names = set(zf.namelist())
            self.assertIn("candidate_manifest.json", names)
            self.assertIn("training_stats.json", names)
            self.assertIn("adapter_config.json", names)
            self.assertIn("adapter_model.safetensors", names)

            manifest = json.loads(zf.read("candidate_manifest.json").decode("utf-8"))
            self.assertEqual(manifest["candidate_type"], "MODEL_CANDIDATE")
            self.assertEqual(manifest["base_model_id"], "Qwen/Qwen2.5-1.5B-Instruct")
            self.assertIn("file_checksums", manifest)

    def test_colab_notebook_structure_and_non_blocking_cells(self):
        nb_path = Path(__file__).resolve().parents[1] / "ICE_Qwen_Colab_Trainer.ipynb"
        self.assertTrue(nb_path.exists(), "Notebook file missing")

        with open(nb_path, "r", encoding="utf-8") as f:
            nb = json.load(f)

        cells = nb.get("cells", [])
        self.assertGreaterEqual(len(cells), 6)

        all_code = "\n".join("".join(c.get("source", [])) for c in cells if c.get("cell_type") == "code")
        self.assertTrue(
            "target_file = 'master_train.jsonl'" in all_code
            or "target_file = 'ice_training_dataset_wfc_v2.jsonl'" in all_code
        )
        self.assertIn("candidates", all_code)
        self.assertTrue(
            "train_on_responses_only" in all_code
            or "DataCollatorForCompletionOnlyLM" in all_code
        )
        self.assertIn("<|im_start|>assistant\\n", all_code)


if __name__ == "__main__":
    unittest.main()
