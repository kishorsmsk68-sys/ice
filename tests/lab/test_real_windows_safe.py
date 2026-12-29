"""
tests/lab/test_real_windows_safe.py
=====================================
Safe real Windows benchmark.

Creates a temporary file inside D:\ICE\lab_test_workspace\<trial_id>\,
verifies its content deterministically, then cleans up.

The test NEVER touches arbitrary user files.
If the workspace root cannot be created, the test marks itself explicitly
as BLOCKED with a reason — it never pretends to pass.
"""
from __future__ import annotations

import os
from pathlib import Path
import shutil
import unittest

from ice.lab.benchmarks.runner import BenchmarkRunner
from ice.lab.benchmarks.task import ExecutableTask, RiskLevel, CriticalityLevel
from ice.lab.environment.windows import WindowsEnvironment
from ice.lab.evaluation.evaluator import Evaluator
from ice.lab.evaluation.verifier import DeterministicVerifier
from ice.lab.schema import Action

WORKSPACE_ROOT = str(Path(__file__).resolve().parents[2] / "lab_test_workspace")
CONTENT = "ICE Phase 1 safe benchmark content.\n"
FILENAME = "phase1_safe_test.txt"


def _file_task() -> ExecutableTask:
    return ExecutableTask(
        task_id="safe_file_task_001",
        name="Create and Verify File",
        category="filesystem",
        description="Creates a text file, verifies its content, then cleans up.",
        difficulty=1,
        risk_level=RiskLevel.SAFE,
        criticality=CriticalityLevel.NON_CRITICAL,
        trial_count=1,
        timeout_ms=5000,
        environment_type="WINDOWS",
        postconditions={
            "file_exists": FILENAME,
            "file_content_contains": {"path": FILENAME, "text": CONTENT.strip()},
        },
        expected_action_schema={"action": "create_file"},
    )


class TestRealWindowsSafeBenchmark(unittest.TestCase):

    def setUp(self):
        # Verify the workspace root is reachable
        try:
            os.makedirs(WORKSPACE_ROOT, exist_ok=True)
        except Exception as exc:
            self.skipTest(
                f"BLOCKED: Cannot create workspace root {WORKSPACE_ROOT!r}: {exc}"
            )

    def test_create_verify_cleanup_file(self):
        env = WindowsEnvironment(working_root=WORKSPACE_ROOT)
        evaluator = Evaluator()
        runner = BenchmarkRunner(env, evaluator)
        task = _file_task()

        def agent(e) -> Action:
            return Action(
                step=1,
                action_type="create_file",
                parameters={"path": FILENAME, "content": CONTENT},
            )

        traces = runner.run_task(task, agent, experiment_id="real-win-001", candidate_id="baseline")

        self.assertEqual(len(traces), 1)
        trace = traces[0]

        # Verify success
        self.assertTrue(
            trace.result.get("success"),
            msg=f"Task failed. Failure: {trace.failure}",
        )

        # Verify deterministic verifier confirms the postcondition
        # (working_dir is cleaned up by cleanup, so verify BEFORE cleanup via trace)
        # The trace should record success=True because verify_postconditions returned True.
        self.assertIsNone(trace.failure, msg="Unexpected failure recorded")

        # Verify working_dir was cleaned up (cleanup called inside runner.run_task finally)
        # The trial dir should no longer exist
        trial_dir = os.path.join(WORKSPACE_ROOT, env._trial_id)
        self.assertFalse(
            os.path.exists(trial_dir),
            msg=f"Trial directory not cleaned up: {trial_dir}",
        )

    def tearDown(self):
        # Belt-and-suspenders: remove workspace root if empty
        if os.path.isdir(WORKSPACE_ROOT):
            try:
                if not os.listdir(WORKSPACE_ROOT):
                    os.rmdir(WORKSPACE_ROOT)
            except Exception:
                pass


if __name__ == "__main__":
    unittest.main()
