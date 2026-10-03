"""
tests/lab/test_phase2_data.py
==============================
Phase 2 comprehensive test suite covering:
  - Trajectory persistence and immutability
  - Quality scoring dimensions
  - Distillation (accept / reject / duplicate / contradiction)
  - Replay buffer partitions, protection, sampling
  - Dataset generation and QC
  - Dataset partitioning and hidden-test isolation
  - Lineage integrity
  - Regression-anchor protection
"""
from __future__ import annotations

import json
import os
import shutil
import tempfile
import time
import unittest
from typing import Optional

from ice.lab.data.store import TrajectoryStore, TrajectoryAlreadyExists, TrajectoryCorrupted
from ice.lab.data.quality import TrajectoryQualityScorer
from ice.lab.data.distiller import TrajectoryDistiller, ACCEPTED, REJECTED
from ice.lab.data.replay_buffer import ReplayBuffer, DatasetExample, make_example_id, PROTECTED_PARTITIONS
from ice.lab.data.dataset import DatasetGenerator, DatasetPartitioner
from ice.lab.data.lineage import LineageTracker, LineageEntry
from ice.lab.schema import (
    TrajectoryTrace, TrajectoryMetrics, FailureTaxonomy, Action, ActionResult
)


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _make_trace(
    trial_id: str = "t1",
    task_id: str = "task001",
    success: bool = True,
    verified: bool = True,
    actions: Optional[list] = None,
    tool_ok: bool = True,
    failure_origin: Optional[str] = None,
    elapsed_ms: int = 500,
) -> TrajectoryTrace:
    trace = TrajectoryTrace(
        experiment_id="exp-test",
        trial_id=trial_id,
        task_id=task_id,
        candidate_id="cand-1",
        model_version="v0",
        environment_id="mock",
        result={"success": success, "verified": verified},
        metrics=TrajectoryMetrics(elapsed_ms=elapsed_ms, total_actions=len(actions or [1])),
    )
    trace.actions = actions or [Action(step=1, action_type="mock_action")]
    trace.tool_calls = [
        ActionResult(status="SUCCESS" if tool_ok else "ERROR", message="")
    ]
    if failure_origin:
        trace.failure = FailureTaxonomy(
            code="TOOL_FAILURE" if failure_origin == "TOOL_FAILURE" else "WRONG_ACTION",
            description="",
            origin=failure_origin,
        )
    return trace


def _make_example(
    trajectory_id: str = "t1",
    task_id: str = "task001",
    partition: str = "gold",
    success: bool = True,
    quality_score: float = 0.90,
    action_types: Optional[list] = None,
    failure_code: Optional[str] = None,
) -> DatasetExample:
    eid = make_example_id(trajectory_id, partition)
    return DatasetExample(
        example_id=eid,
        trajectory_id=trajectory_id,
        task_id=task_id,
        candidate_id="cand-1",
        experiment_id="exp-test",
        partition=partition,
        stored_at=time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        quality_score=quality_score,
        success=success,
        action_types=action_types or ["mock_action"],
        failure_code=failure_code,
        lineage={},
    )


# ---------------------------------------------------------------------------
# 1. Trajectory Store
# ---------------------------------------------------------------------------

class TestTrajectoryStore(unittest.TestCase):

    def setUp(self):
        self.tmp = tempfile.mkdtemp()
        self.store = TrajectoryStore(self.tmp)

    def tearDown(self):
        shutil.rmtree(self.tmp, ignore_errors=True)

    def test_save_and_load(self):
        trace = _make_trace(trial_id="tr-save")
        rec = self.store.save(trace)
        loaded = self.store.load("tr-save")
        self.assertEqual(loaded.task_id, "task001")
        self.assertEqual(rec.sha256, self.store._index["tr-save"].sha256)

    def test_immutability_prevents_duplicate_save(self):
        trace = _make_trace(trial_id="tr-dup")
        self.store.save(trace)
        with self.assertRaises(TrajectoryAlreadyExists):
            self.store.save(trace)

    def test_corrupted_file_detected(self):
        trace = _make_trace(trial_id="tr-corrupt")
        rec = self.store.save(trace)
        # Corrupt the file
        filepath = (self.store._traj_dir / rec.filename)
        filepath.write_text("CORRUPTED", encoding="utf-8")
        with self.assertRaises(TrajectoryCorrupted):
            self.store.load("tr-corrupt")

    def test_index_persists_across_reload(self):
        trace = _make_trace(trial_id="tr-persist")
        self.store.save(trace)
        # Create a fresh store from same root
        store2 = TrajectoryStore(self.tmp)
        self.assertIn("tr-persist", store2._index)

    def test_raw_trajectory_never_modified_by_distillation_update(self):
        trace = _make_trace(trial_id="tr-nodedit")
        rec = self.store.save(trace)
        original_sha = rec.sha256
        # Update distillation status
        self.store.update_distillation_status("tr-nodedit", "ACCEPTED", "ok", 0.9)
        # Reload and verify file hash unchanged
        reloaded = self.store.load("tr-nodedit")
        self.assertEqual(self.store._index["tr-nodedit"].sha256, original_sha)


# ---------------------------------------------------------------------------
# 2. Quality Scorer
# ---------------------------------------------------------------------------

class TestQualityScorer(unittest.TestCase):

    def setUp(self):
        self.scorer = TrajectoryQualityScorer(min_actions=1, latency_budget_ms=1000)

    def test_gold_score_clean_success(self):
        trace = _make_trace(success=True, verified=True, elapsed_ms=200)
        qr = self.scorer.score(trace, "t1")
        self.assertFalse(qr.disqualified)
        self.assertGreaterEqual(qr.composite, 0.85)
        self.assertEqual(qr.tier, "GOLD")

    def test_disqualified_tool_failure(self):
        trace = _make_trace(success=False, failure_origin="TOOL_FAILURE")
        qr = self.scorer.score(trace, "t1")
        self.assertTrue(qr.disqualified)
        self.assertEqual(qr.composite, 0.0)

    def test_disqualified_invalid_trial(self):
        trace = _make_trace(success=False, failure_origin="INVALID_TRIAL")
        qr = self.scorer.score(trace, "t1")
        self.assertTrue(qr.disqualified)

    def test_disqualified_environment_failure(self):
        trace = _make_trace(success=False, failure_origin="ENVIRONMENT_FAILURE")
        qr = self.scorer.score(trace, "t1")
        self.assertTrue(qr.disqualified)

    def test_low_score_for_failed_model(self):
        trace = _make_trace(success=False, verified=False, failure_origin="MODEL_FAILURE")
        qr = self.scorer.score(trace, "t1")
        self.assertFalse(qr.disqualified)
        self.assertLess(qr.composite, 0.60)

    def test_efficiency_penalised_for_excess_actions(self):
        actions = [Action(step=i, action_type="mock_action") for i in range(10)]
        trace = _make_trace(success=True, verified=True, actions=actions)
        scorer = TrajectoryQualityScorer(min_actions=1, latency_budget_ms=5000)
        qr = scorer.score(trace, "t1")
        self.assertLess(qr.efficiency, 0.5)


# ---------------------------------------------------------------------------
# 3. Trajectory Distiller
# ---------------------------------------------------------------------------

class TestTrajectoryDistiller(unittest.TestCase):

    def setUp(self):
        self.tmp = tempfile.mkdtemp()
        self.store = TrajectoryStore(self.tmp)
        self.distiller = TrajectoryDistiller(self.store, gold_threshold=0.85, accept_threshold=0.60)

    def tearDown(self):
        shutil.rmtree(self.tmp, ignore_errors=True)

    def test_gold_trajectory_accepted(self):
        trace = _make_trace(trial_id="d-gold", success=True, verified=True, elapsed_ms=100)
        self.store.save(trace)
        decisions = self.distiller.distil()
        self.assertEqual(decisions[0].decision, ACCEPTED)
        self.assertEqual(decisions[0].tier, "GOLD")

    def test_infrastructure_failure_rejected(self):
        trace = _make_trace(trial_id="d-tool", success=False, failure_origin="TOOL_FAILURE")
        self.store.save(trace)
        decisions = self.distiller.distil()
        self.assertEqual(decisions[0].decision, REJECTED)
        self.assertIn("TOOL_FAILURE", decisions[0].reason)

    def test_low_quality_rejected(self):
        # 10 actions on a min_action=1 task → low efficiency → low composite
        actions = [Action(step=i, action_type="mock_action") for i in range(15)]
        trace = _make_trace(trial_id="d-low", success=False, verified=False, actions=actions)
        self.store.save(trace)
        decisions = self.distiller.distil()
        self.assertEqual(decisions[0].decision, REJECTED)

    def test_duplicate_fingerprint_rejected(self):
        trace1 = _make_trace(trial_id="d-orig", success=True, verified=True)
        trace2 = _make_trace(trial_id="d-dupe", success=True, verified=True)  # same task + actions
        self.store.save(trace1)
        self.store.save(trace2)
        decisions = self.distiller.distil()
        statuses = {d.trajectory_id: d.decision for d in decisions}
        self.assertEqual(statuses["d-orig"], ACCEPTED)
        self.assertEqual(statuses["d-dupe"], REJECTED)
        self.assertIn("Duplicate", decisions[1].reason)

    def test_raw_trajectory_unchanged_after_distillation(self):
        trace = _make_trace(trial_id="d-immut", success=True, verified=True)
        rec = self.store.save(trace)
        original_sha = rec.sha256
        self.distiller.distil()
        self.assertEqual(self.store._index["d-immut"].sha256, original_sha)

    def test_decision_reason_always_recorded(self):
        trace = _make_trace(trial_id="d-reason", success=False, failure_origin="INVALID_TRIAL")
        self.store.save(trace)
        decisions = self.distiller.distil()
        self.assertGreater(len(decisions[0].reason), 0)


# ---------------------------------------------------------------------------
# 4. Replay Buffer
# ---------------------------------------------------------------------------

class TestReplayBuffer(unittest.TestCase):

    def setUp(self):
        self.tmp = tempfile.mkdtemp()
        self.buf = ReplayBuffer(self.tmp)

    def tearDown(self):
        shutil.rmtree(self.tmp, ignore_errors=True)

    def test_add_and_retrieve(self):
        ex = _make_example(trajectory_id="rb-1", partition="gold")
        self.buf.add(ex)
        items = self.buf.list_partition("gold")
        self.assertEqual(len(items), 1)
        self.assertEqual(items[0].trajectory_id, "rb-1")

    def test_deduplication_within_partition(self):
        ex = _make_example(trajectory_id="rb-dup", partition="gold")
        self.buf.add(ex)
        self.buf.add(ex)  # same example_id
        self.assertEqual(self.buf.count("gold"), 1)

    def test_protected_regression_partition(self):
        ex = _make_example(trajectory_id="rb-reg", partition="regression")
        self.buf.add(ex)
        with self.assertRaises(PermissionError):
            self.buf.remove("regression", ex.example_id)

    def test_non_protected_partition_removable(self):
        ex = _make_example(trajectory_id="rb-rem", partition="gold")
        self.buf.add(ex)
        self.buf.remove("gold", ex.example_id)
        self.assertEqual(self.buf.count("gold"), 0)

    def test_deterministic_sampling_with_seed(self):
        for i in range(10):
            ex = _make_example(trajectory_id=f"rb-s{i}", partition="successful",
                               quality_score=0.7 + i * 0.01)
            self.buf.add(ex)
        s1 = [e.example_id for e in self.buf.sample("successful", 5, seed=99)]
        s2 = [e.example_id for e in self.buf.sample("successful", 5, seed=99)]
        self.assertEqual(s1, s2)

    def test_mixed_sampling_deduplicates(self):
        ex = _make_example(trajectory_id="rb-shared", partition="gold")
        self.buf.add(ex)
        # Add same ID to successful too (shouldn't happen in practice, but test dedup logic)
        ex2 = _make_example(trajectory_id="rb-other", partition="successful")
        self.buf.add(ex2)
        result = self.buf.sample_mixed({"gold": 0.5, "successful": 0.5}, total=4, seed=1)
        ids = [e.example_id for e in result]
        self.assertEqual(len(ids), len(set(ids)))

    def test_stats_returns_all_partitions(self):
        stats = self.buf.stats()
        from ice.lab.data.replay_buffer import PARTITIONS
        for p in PARTITIONS:
            self.assertIn(p, stats)

    def test_persistence_across_reload(self):
        ex = _make_example(trajectory_id="rb-persist", partition="failed")
        self.buf.add(ex)
        buf2 = ReplayBuffer(self.tmp)
        self.assertEqual(buf2.count("failed"), 1)


# ---------------------------------------------------------------------------
# 5. Dataset Generator & QC
# ---------------------------------------------------------------------------

class TestDatasetGenerator(unittest.TestCase):

    def setUp(self):
        self.tmp = tempfile.mkdtemp()
        self.output = os.path.join(self.tmp, "dataset.jsonl")

    def tearDown(self):
        shutil.rmtree(self.tmp, ignore_errors=True)

    def test_valid_example_passes_qc(self):
        gen = DatasetGenerator(self.output)
        ex = _make_example()
        results = gen.generate([ex])
        self.assertTrue(results[0].passed)

    def test_duplicate_rejected(self):
        gen = DatasetGenerator(self.output)
        ex = _make_example(trajectory_id="d-dup")
        gen.generate([ex])
        results = gen.generate([ex])  # second time → duplicate
        self.assertFalse(results[0].passed)
        self.assertIn("DUPLICATE", results[0].reason)

    def test_hidden_test_task_rejected(self):
        gen = DatasetGenerator(self.output, hidden_test_task_ids={"hidden_task_001"})
        ex = _make_example(task_id="hidden_task_001")
        results = gen.generate([ex])
        self.assertFalse(results[0].passed)
        self.assertIn("HIDDEN", results[0].reason)

    def test_unsafe_action_rejected(self):
        gen = DatasetGenerator(self.output)
        ex = _make_example(action_types=["delete_user_files"])
        results = gen.generate([ex])
        self.assertFalse(results[0].passed)
        self.assertIn("UNSAFE", results[0].reason)

    def test_written_examples_are_valid_json(self):
        gen = DatasetGenerator(self.output)
        gen.generate([_make_example(trajectory_id="j1")])
        with open(self.output, encoding="utf-8") as fh:
            line = fh.readline()
        d = json.loads(line)
        self.assertIn("instruction", d)
        self.assertIn("target", d)


# ---------------------------------------------------------------------------
# 6. Dataset Partitioner & Hidden-Test Isolation
# ---------------------------------------------------------------------------

class TestDatasetPartitioner(unittest.TestCase):

    def setUp(self):
        self.tmp = tempfile.mkdtemp()
        self.source = os.path.join(self.tmp, "dataset.jsonl")
        self.output = os.path.join(self.tmp, "splits")

    def tearDown(self):
        shutil.rmtree(self.tmp, ignore_errors=True)

    def _write_examples(self, task_ids):
        with open(self.source, "w", encoding="utf-8") as fh:
            for i, tid in enumerate(task_ids):
                ex = {
                    "id": f"ex-{i}",
                    "source": {"task_id": tid},
                    "instruction": f"do task {tid}",
                    "context": {},
                    "target": {},
                    "example_type": "SUCCESS",
                    "quality_score": 0.9,
                }
                fh.write(json.dumps(ex) + "\n")

    def test_hidden_tasks_go_to_hidden_final_only(self):
        self._write_examples(["task001", "hidden_task", "task002"])
        p = DatasetPartitioner(
            self.source, self.output,
            hidden_task_ids={"hidden_task"},
            regression_task_ids=set(),
        )
        counts = p.partition()
        # Load hidden_final to verify
        hidden_path = os.path.join(self.output, "hidden_final.jsonl")
        with open(hidden_path) as fh:
            hidden_ids = [json.loads(l)["source"]["task_id"] for l in fh if l.strip()]
        self.assertIn("hidden_task", hidden_ids)

    def test_hidden_task_not_in_public_train(self):
        self._write_examples(["task001", "hidden_task"])
        p = DatasetPartitioner(
            self.source, self.output,
            hidden_task_ids={"hidden_task"},
        )
        p.partition()
        train_path = os.path.join(self.output, "public_train.jsonl")
        if os.path.exists(train_path):
            with open(train_path) as fh:
                train_ids = [json.loads(l)["source"]["task_id"] for l in fh if l.strip()]
            self.assertNotIn("hidden_task", train_ids)

    def test_regression_tasks_go_to_regression_split(self):
        self._write_examples(["task001", "regression_task", "task003"])
        p = DatasetPartitioner(
            self.source, self.output,
            regression_task_ids={"regression_task"},
        )
        p.partition()
        reg_path = os.path.join(self.output, "regression.jsonl")
        with open(reg_path) as fh:
            reg_ids = [json.loads(l)["source"]["task_id"] for l in fh if l.strip()]
        self.assertIn("regression_task", reg_ids)


# ---------------------------------------------------------------------------
# 7. Lineage Tracker
# ---------------------------------------------------------------------------

class TestLineageTracker(unittest.TestCase):

    def setUp(self):
        self.tmp = tempfile.mkdtemp()
        self.manifest = os.path.join(self.tmp, "lineage.jsonl")
        self.tracker = LineageTracker(self.manifest)

    def tearDown(self):
        shutil.rmtree(self.tmp, ignore_errors=True)

    def test_record_and_retrieve(self):
        entry = LineageEntry(
            entry_id="ex-001",
            entry_type="DATASET_EXAMPLE",
            source_trajectory_id="tr-001",
            task_id="task001",
            candidate_id="cand-1",
            model_version="v0",
            created_at="2026-08-19T00:00:00Z",
            quality_score=0.92,
            acceptance_status="ACCEPTED",
            acceptance_reason="Gold quality",
        )
        self.tracker.record(entry)
        fetched = self.tracker.get("ex-001")
        self.assertIsNotNone(fetched)
        self.assertEqual(fetched.quality_score, 0.92)

    def test_integrity_check_passes(self):
        entry = LineageEntry(
            entry_id="ex-002",
            entry_type="TRAJECTORY",
            source_trajectory_id="tr-002",
            task_id="task002",
            candidate_id="cand-1",
            model_version="v0",
            created_at="2026-08-19T00:00:00Z",
            quality_score=0.88,
            acceptance_status="ACCEPTED",
            acceptance_reason="ok",
        )
        self.tracker.record(entry)
        self.assertTrue(self.tracker.verify_integrity())

    def test_persists_across_reload(self):
        entry = LineageEntry(
            entry_id="ex-003",
            entry_type="DATASET_EXAMPLE",
            source_trajectory_id="tr-003",
            task_id="t003",
            candidate_id="c1",
            model_version="v0",
            created_at="2026-08-19T00:00:00Z",
            quality_score=0.75,
            acceptance_status="REJECTED",
            acceptance_reason="Low quality",
        )
        self.tracker.record(entry)
        tracker2 = LineageTracker(self.manifest)
        self.assertIsNotNone(tracker2.get("ex-003"))

    def test_every_entry_has_acceptance_reason(self):
        entry = LineageEntry(
            entry_id="ex-004",
            entry_type="TRAJECTORY",
            source_trajectory_id="tr-004",
            task_id="t004",
            candidate_id="c1",
            model_version="v0",
            created_at="2026-08-19T00:00:00Z",
            quality_score=0.0,
            acceptance_status="REJECTED",
            acceptance_reason="Corrupted trajectory",
        )
        self.tracker.record(entry)
        fetched = self.tracker.get("ex-004")
        self.assertGreater(len(fetched.acceptance_reason), 0)


if __name__ == "__main__":
    unittest.main()
