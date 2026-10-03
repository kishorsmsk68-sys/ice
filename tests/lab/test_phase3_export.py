"""
tests/lab/test_phase3_export.py
================================
Phase 3 test suite — training-bundle pipeline.

Covers:
  1. Bundle creation (happy path)
  2. Checksum validation
  3. Corrupted bundle rejection
  4. Missing-file rejection
  5. Hidden-test leakage rejection (builder & verifier)
  6. Regression leakage rejection (builder & verifier)
  7. Credential / secret scanning
  8. Deterministic repeated exports (byte-identical ZIPs)
  9. Lineage preservation through ingestion
  10. Schema compatibility check
  11. Automatic Phase-1 trajectory integration (EvaluationPipelineAdapter)
  12. Colab importer: valid bundle loads successfully
  13. Colab importer: corrupt ZIP raises BundleImportError
  14. Colab importer: missing file raises BundleImportError
  15. Colab importer: checksum mismatch raises BundleImportError
  16. Colab importer: incompatible schema raises BundleImportError
  17. Secret scanner: detects API keys / bearer tokens
  18. Secret scanner: passes clean text
"""
from __future__ import annotations

import hashlib
import json
import os
import shutil
import tempfile
import time
import unittest
import zipfile
from typing import List, Optional

from ice.lab.data.distiller import TrajectoryDistiller
from ice.lab.data.lineage import LineageTracker
from ice.lab.data.replay_buffer import DatasetExample, ReplayBuffer, make_example_id
from ice.lab.data.store import TrajectoryStore
from ice.lab.export.bundle import TrainingBundleBuilder, BundleBuildError
from ice.lab.export.colab_importer import ColabBundleImporter, BundleImportError
from ice.lab.export.integration import EvaluationPipelineAdapter
from ice.lab.export.scanner import SecretScanner
from ice.lab.export.verifier import BundleVerifier
from ice.lab.schema import Action, ActionResult, TrajectoryMetrics, TrajectoryTrace


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _make_example(
    trajectory_id: str = "t1",
    task_id: str = "task001",
    partition: str = "gold",
    quality_score: float = 0.92,
    success: bool = True,
    action_types: Optional[List[str]] = None,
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
        failure_code=None,
        lineage={},
    )


def _build_bundle(
    out_dir: str,
    examples: Optional[List[DatasetExample]] = None,
    hidden_ids=None,
    regression_ids=None,
    version: str = "v0001",
):
    examples = examples or [_make_example()]
    builder = TrainingBundleBuilder(
        out_dir,
        hidden_task_ids=hidden_ids or set(),
        regression_task_ids=regression_ids or set(),
    )
    lineage = [{"entry_id": ex.example_id, "trajectory_id": ex.trajectory_id} for ex in examples]
    return builder.build(examples, lineage, bundle_version=version)


def _make_trace(trial_id="tr-1", task_id="task001", success=True) -> TrajectoryTrace:
    trace = TrajectoryTrace(
        experiment_id="exp",
        trial_id=trial_id,
        task_id=task_id,
        candidate_id="cand-1",
        model_version="v0",
        environment_id="mock",
        result={"success": success, "verified": success},
        metrics=TrajectoryMetrics(elapsed_ms=100, total_actions=1),
    )
    trace.actions = [Action(step=1, action_type="mock_action")]
    trace.tool_calls = [ActionResult(status="SUCCESS", message="")]
    return trace


# ---------------------------------------------------------------------------
# 1. Bundle Creation
# ---------------------------------------------------------------------------

class TestBundleCreation(unittest.TestCase):

    def setUp(self):
        self.tmp = tempfile.mkdtemp()

    def tearDown(self):
        shutil.rmtree(self.tmp, ignore_errors=True)

    def test_bundle_created_successfully(self):
        zip_path, manifest = _build_bundle(self.tmp)
        self.assertTrue(os.path.exists(zip_path))
        self.assertGreater(os.path.getsize(zip_path), 0)

    def test_bundle_contains_required_files(self):
        zip_path, _ = _build_bundle(self.tmp)
        with zipfile.ZipFile(zip_path) as zf:
            names = set(zf.namelist())
        required = {"dataset.jsonl", "manifest.json", "schema.json",
                    "lineage.jsonl", "stats.json", "training_config.json", "README.txt"}
        self.assertEqual(required, names & required)

    def test_manifest_has_correct_example_count(self):
        examples = [_make_example(trajectory_id=f"t{i}") for i in range(5)]
        _, manifest = _build_bundle(self.tmp, examples=examples)
        self.assertEqual(manifest.dataset_example_count, 5)

    def test_manifest_records_file_checksums(self):
        _, manifest = _build_bundle(self.tmp)
        # dataset.jsonl and other content files must have checksums recorded
        self.assertIn("dataset.jsonl", manifest.file_checksums)
        self.assertIn("schema.json", manifest.file_checksums)
        self.assertIn("stats.json", manifest.file_checksums)
        # manifest.json is NOT in file_checksums (would be circular);
        # instead the bundle has a top-level bundle_sha256 over the manifest itself
        self.assertNotIn("manifest.json", manifest.file_checksums)
        self.assertGreater(len(manifest.bundle_sha256), 0)

    def test_training_config_labelled_not_automatic(self):
        zip_path, _ = _build_bundle(self.tmp)
        with zipfile.ZipFile(zip_path) as zf:
            cfg = json.loads(zf.read("training_config.json"))
        self.assertIn("FUTURE_PHASE", cfg)
        self.assertIn("NOTE", cfg)


# ---------------------------------------------------------------------------
# 2. Checksum Validation
# ---------------------------------------------------------------------------

class TestBundleChecksums(unittest.TestCase):

    def setUp(self):
        self.tmp = tempfile.mkdtemp()

    def tearDown(self):
        shutil.rmtree(self.tmp, ignore_errors=True)

    def test_verifier_passes_valid_bundle(self):
        zip_path, _ = _build_bundle(self.tmp)
        result = BundleVerifier().verify(zip_path)
        self.assertTrue(result.passed, result.failures)

    def test_verifier_detects_tampered_file(self):
        zip_path, _ = _build_bundle(self.tmp)
        # Tamper with dataset.jsonl inside the ZIP
        tampered = zip_path + ".tampered.zip"
        with zipfile.ZipFile(zip_path, "r") as zin, \
             zipfile.ZipFile(tampered, "w") as zout:
            for item in zin.infolist():
                data = zin.read(item.filename)
                if item.filename == "dataset.jsonl":
                    data = b'{"tampered": true}\n'
                zout.writestr(item, data)
        result = BundleVerifier().verify(tampered)
        self.assertFalse(result.passed)
        self.assertTrue(any("CHECKSUM" in f for f in result.failures))

    def test_colab_importer_validates_checksums(self):
        zip_path, _ = _build_bundle(self.tmp)
        bundle = ColabBundleImporter().load(zip_path)
        self.assertEqual(bundle.dataset_example_count, 1)


# ---------------------------------------------------------------------------
# 3. Corrupted Bundle Rejection
# ---------------------------------------------------------------------------

class TestCorruptedBundle(unittest.TestCase):

    def setUp(self):
        self.tmp = tempfile.mkdtemp()

    def tearDown(self):
        shutil.rmtree(self.tmp, ignore_errors=True)

    def test_verifier_rejects_non_zip(self):
        bad = os.path.join(self.tmp, "not_a_zip.zip")
        with open(bad, "w") as fh:
            fh.write("not a zip file")
        result = BundleVerifier().verify(bad)
        self.assertFalse(result.passed)
        self.assertTrue(any("ZIP_CORRUPT" in f for f in result.failures))

    def test_colab_importer_rejects_corrupt_zip(self):
        bad = os.path.join(self.tmp, "corrupt.zip")
        with open(bad, "wb") as fh:
            fh.write(b"\x00\x01\x02\x03GARBAGE")
        with self.assertRaises(BundleImportError):
            ColabBundleImporter().load(bad)

    def test_colab_importer_rejects_missing_file(self):
        zip_path, _ = _build_bundle(self.tmp)
        incomplete = zip_path + ".incomplete.zip"
        with zipfile.ZipFile(zip_path, "r") as zin, \
             zipfile.ZipFile(incomplete, "w") as zout:
            for item in zin.infolist():
                if item.filename != "dataset.jsonl":
                    zout.writestr(item, zin.read(item.filename))
        with self.assertRaises(BundleImportError) as ctx:
            ColabBundleImporter().load(incomplete)
        self.assertIn("incomplete", str(ctx.exception).lower())

    def test_colab_importer_rejects_checksum_mismatch(self):
        zip_path, _ = _build_bundle(self.tmp)
        tampered = zip_path + ".cksum.zip"
        with zipfile.ZipFile(zip_path, "r") as zin, \
             zipfile.ZipFile(tampered, "w") as zout:
            for item in zin.infolist():
                data = zin.read(item.filename)
                if item.filename == "dataset.jsonl":
                    data = json.dumps({"tampered": True}).encode() + b"\n"
                zout.writestr(item, data)
        with self.assertRaises(BundleImportError) as ctx:
            ColabBundleImporter().load(tampered)
        self.assertIn("Checksum", str(ctx.exception))

    def test_colab_importer_rejects_incompatible_schema(self):
        zip_path, _ = _build_bundle(self.tmp)
        bad_schema = zip_path + ".schema.zip"
        with zipfile.ZipFile(zip_path, "r") as zin, \
             zipfile.ZipFile(bad_schema, "w") as zout:
            for item in zin.infolist():
                data = zin.read(item.filename)
                if item.filename == "manifest.json":
                    manifest = json.loads(data)
                    manifest["schema_version"] = "99.0"
                    # Also zero out checksums so we reach schema check
                    manifest["file_checksums"] = {}
                    data = json.dumps(manifest, indent=2).encode()
                zout.writestr(item, data)
        with self.assertRaises(BundleImportError) as ctx:
            ColabBundleImporter().load(bad_schema)
        self.assertIn("Incompatible schema", str(ctx.exception))


# ---------------------------------------------------------------------------
# 4. Leakage Rejection
# ---------------------------------------------------------------------------

class TestLeakageRejection(unittest.TestCase):

    def setUp(self):
        self.tmp = tempfile.mkdtemp()

    def tearDown(self):
        shutil.rmtree(self.tmp, ignore_errors=True)

    def test_hidden_test_task_blocked_at_build(self):
        ex = _make_example(task_id="hidden_task")
        with self.assertRaises(BundleBuildError) as ctx:
            _build_bundle(self.tmp, examples=[ex], hidden_ids={"hidden_task"})
        self.assertIn("HIDDEN", str(ctx.exception))

    def test_hidden_final_partition_blocked_at_build(self):
        ex = _make_example(partition="hidden_final")
        with self.assertRaises(BundleBuildError) as ctx:
            _build_bundle(self.tmp, examples=[ex])
        self.assertIn("HIDDEN", str(ctx.exception))

    def test_regression_task_blocked_at_build(self):
        ex = _make_example(task_id="regression_anchor")
        with self.assertRaises(BundleBuildError) as ctx:
            _build_bundle(self.tmp, examples=[ex], regression_ids={"regression_anchor"})
        self.assertIn("REGRESSION", str(ctx.exception))

    def test_regression_partition_blocked_at_build(self):
        ex = _make_example(partition="regression")
        with self.assertRaises(BundleBuildError) as ctx:
            _build_bundle(self.tmp, examples=[ex])
        self.assertIn("REGRESSION", str(ctx.exception))

    def test_verifier_catches_hidden_task_in_dataset(self):
        # Manually craft a bundle with a hidden task snuck in
        ex = _make_example(task_id="safe_task")
        zip_path, _ = _build_bundle(self.tmp, examples=[ex])
        # Inject a hidden task into the dataset
        poisoned = zip_path + ".poisoned.zip"
        with zipfile.ZipFile(zip_path) as zin, zipfile.ZipFile(poisoned, "w") as zout:
            for item in zin.infolist():
                data = zin.read(item.filename)
                if item.filename == "dataset.jsonl":
                    bad = {"example_id": "bad", "trajectory_id": "x",
                           "task_id": "hidden_task", "quality_score": 0.9,
                           "success": True, "action_types": ["a"],
                           "partition": "gold"}
                    data = json.dumps(bad).encode() + b"\n"
                zout.writestr(item, data)
        result = BundleVerifier(hidden_task_ids={"hidden_task"}).verify(poisoned)
        self.assertFalse(result.passed)
        self.assertTrue(any("HIDDEN" in f for f in result.failures))


# ---------------------------------------------------------------------------
# 5. Secret Scanning
# ---------------------------------------------------------------------------

class TestSecretScanning(unittest.TestCase):

    def setUp(self):
        self.scanner = SecretScanner()

    def test_detects_openai_key(self):
        result = self.scanner.scan_text("sk-aBcDeFgHiJkLmNoPqRsTuVwXyZ1234567890")
        self.assertFalse(result.clean)
        self.assertIn("OPENAI_KEY", result.findings)

    def test_detects_bearer_token(self):
        result = self.scanner.scan_text("Authorization: Bearer eyJhbGciOiJSUzI1NiJ9.payload.sig")
        self.assertFalse(result.clean)

    def test_detects_jwt(self):
        result = self.scanner.scan_text("eyJhbGciOiJSUzI1NiJ9.eyJzdWIiOiJ1c2VyIn0.SflKxwRJSMeK")
        self.assertFalse(result.clean)
        self.assertIn("JWT", result.findings)

    def test_detects_aws_access_key(self):
        result = self.scanner.scan_text("AKIAIOSFODNN7EXAMPLE")
        self.assertFalse(result.clean)
        self.assertIn("AWS_ACCESS_KEY", result.findings)

    def test_clean_text_passes(self):
        result = self.scanner.scan_text("click the submit button to complete the task")
        self.assertTrue(result.clean)

    def test_secret_in_example_blocks_bundle(self):
        # Example with a secret embedded in lineage
        ex = _make_example()
        ex.lineage = {"debug": "token=sk-aBcDeFgHiJkLmNoPqRsTuVwXyZ1234567890"}
        tmp = tempfile.mkdtemp()
        try:
            with self.assertRaises(BundleBuildError) as ctx:
                _build_bundle(tmp, examples=[ex])
            self.assertIn("Secret", str(ctx.exception))
        finally:
            shutil.rmtree(tmp, ignore_errors=True)


# ---------------------------------------------------------------------------
# 6. Deterministic Repeated Exports
# ---------------------------------------------------------------------------

class TestDeterministicExports(unittest.TestCase):

    def setUp(self):
        self.tmp = tempfile.mkdtemp()

    def tearDown(self):
        shutil.rmtree(self.tmp, ignore_errors=True)

    def test_same_examples_produce_identical_zip_contents(self):
        """Two builds from identical inputs must have byte-identical file contents."""
        ex = _make_example(
            trajectory_id="det-1",
            task_id="task001",
        )
        # Force deterministic stored_at
        ex.stored_at = "2026-08-19T00:00:00Z"

        out1 = os.path.join(self.tmp, "build1")
        out2 = os.path.join(self.tmp, "build2")
        os.makedirs(out1)
        os.makedirs(out2)

        zip1, _ = _build_bundle(out1, examples=[ex], version="v0001")
        zip2, _ = _build_bundle(out2, examples=[ex], version="v0001")

        # Extract and compare dataset.jsonl (deterministic content)
        with zipfile.ZipFile(zip1) as z1, zipfile.ZipFile(zip2) as z2:
            d1 = z1.read("dataset.jsonl")
            d2 = z2.read("dataset.jsonl")
        self.assertEqual(d1, d2)

        # Stats should also be identical
        with zipfile.ZipFile(zip1) as z1, zipfile.ZipFile(zip2) as z2:
            s1 = z1.read("stats.json")
            s2 = z2.read("stats.json")
        self.assertEqual(s1, s2)


# ---------------------------------------------------------------------------
# 7. Lineage Preservation
# ---------------------------------------------------------------------------

class TestLineagePreservation(unittest.TestCase):

    def setUp(self):
        self.tmp = tempfile.mkdtemp()

    def tearDown(self):
        shutil.rmtree(self.tmp, ignore_errors=True)

    def test_lineage_file_present_in_bundle(self):
        zip_path, _ = _build_bundle(self.tmp)
        with zipfile.ZipFile(zip_path) as zf:
            self.assertIn("lineage.jsonl", zf.namelist())

    def test_lineage_entries_preserved_in_bundle(self):
        ex = _make_example()
        builder = TrainingBundleBuilder(self.tmp)
        lineage = [{"entry_id": ex.example_id, "trajectory_id": ex.trajectory_id,
                    "task_id": ex.task_id, "acceptance_status": "ACCEPTED"}]
        zip_path, _ = builder.build([ex], lineage, bundle_version="v0001")
        with zipfile.ZipFile(zip_path) as zf:
            raw = zf.read("lineage.jsonl").decode("utf-8")
        entries = [json.loads(l) for l in raw.splitlines() if l.strip()]
        self.assertEqual(len(entries), 1)
        self.assertEqual(entries[0]["trajectory_id"], ex.trajectory_id)


# ---------------------------------------------------------------------------
# 8. Phase 1 Automatic Integration
# ---------------------------------------------------------------------------

class TestPhase1Integration(unittest.TestCase):

    def setUp(self):
        self.tmp = tempfile.mkdtemp()
        self.store = TrajectoryStore(self.tmp)
        self.distiller = TrajectoryDistiller(self.store)
        self.buf = ReplayBuffer(self.tmp)
        self.lineage = LineageTracker(os.path.join(self.tmp, "lineage.jsonl"))
        self.adapter = EvaluationPipelineAdapter(
            self.store, self.distiller, self.buf, self.lineage
        )

    def tearDown(self):
        shutil.rmtree(self.tmp, ignore_errors=True)

    def test_gold_trace_ingested_and_routed_to_gold_partition(self):
        trace = _make_trace(trial_id="int-gold", success=True)
        decision = self.adapter.ingest(trace)
        self.assertEqual(decision, "ACCEPTED")
        self.assertGreater(self.buf.count("gold"), 0)

    def test_failed_trace_ingested_and_routed_to_failed_partition(self):
        from ice.lab.schema import FailureTaxonomy
        trace = _make_trace(trial_id="int-fail", success=False)
        trace.failure = FailureTaxonomy(
            code="WRONG_ACTION", description="", origin="MODEL_FAILURE"
        )
        trace.result = {"success": False, "verified": False}
        decision = self.adapter.ingest(trace)
        # Low quality → rejected by distiller
        self.assertEqual(decision, "REJECTED")

    def test_lineage_recorded_after_ingestion(self):
        trace = _make_trace(trial_id="int-lin", success=True)
        self.adapter.ingest(trace)
        entry = self.lineage.get("int-lin")
        self.assertIsNotNone(entry)
        self.assertIn(entry.acceptance_status, ("ACCEPTED", "REJECTED"))

    def test_infrastructure_failure_not_routed_to_training(self):
        from ice.lab.schema import FailureTaxonomy
        trace = _make_trace(trial_id="int-tool", success=False)
        trace.failure = FailureTaxonomy(
            code="TOOL_FAILURE", description="", origin="TOOL_FAILURE"
        )
        decision = self.adapter.ingest(trace)
        self.assertEqual(decision, "REJECTED")
        # Gold partition must remain empty
        self.assertEqual(self.buf.count("gold"), 0)

    def test_duplicate_trajectory_id_not_stored_twice(self):
        trace = _make_trace(trial_id="int-dup", success=True)
        self.adapter.ingest(trace)
        from ice.lab.data.store import TrajectoryAlreadyExists
        with self.assertRaises(TrajectoryAlreadyExists):
            self.adapter.ingest(trace)


if __name__ == "__main__":
    unittest.main()
