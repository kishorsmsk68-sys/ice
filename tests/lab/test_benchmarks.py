"""
tests/lab/test_benchmarks.py
==============================
Tests for:
  - BenchmarkRegistry (public/regression/hidden isolation)
  - ExecutableTask lifecycle (reset→preconditions→execute→verify→cleanup)
  - BenchmarkRunner with MockEnvironment
  - INVALID_TRIAL handling on reset failure
  - TOOL_FAILURE classification when tool crashes
  - Repeated-trial metric aggregation
  - Hidden-test isolation (optimizer cannot access HIDDEN_FINAL results)
"""
from __future__ import annotations

import unittest
from typing import Optional

from ice.lab.benchmarks.registry import BenchmarkRegistry
from ice.lab.benchmarks.runner import BenchmarkRunner
from ice.lab.benchmarks.task import ExecutableTask, RiskLevel, CriticalityLevel
from ice.lab.environment.mock import MockEnvironment
from ice.lab.evaluation.evaluator import Evaluator, MetricsAggregator
from ice.lab.evaluation.taxonomy import FailureOrigin
from ice.lab.schema import Action


def _make_task(trial_count: int = 1, expected: str = "mock_action") -> ExecutableTask:
    return ExecutableTask(
        task_id="test_task_001",
        name="Test Task",
        category="mock",
        description="Unit test task",
        difficulty=1,
        risk_level=RiskLevel.SAFE,
        criticality=CriticalityLevel.NON_CRITICAL,
        trial_count=trial_count,
        timeout_ms=2000,
        environment_type="MOCK",
        expected_action_schema={"action": expected},
    )


class TestBenchmarkRegistry(unittest.TestCase):
    def test_hidden_final_isolation(self):
        reg = BenchmarkRegistry()
        task = _make_task()
        reg.register_task(task, "OFFLINE_CORE", "HIDDEN_FINAL")

        # Regression suite must NOT expose hidden tasks
        regression_tasks = reg.get_regression_suite()
        self.assertNotIn(task, regression_tasks)

        # Optimizer can't access hidden_final expected results directly —
        # we verify the hidden_final list is a separate attribute
        self.assertIn(task, reg.hidden_final)
        self.assertNotIn(task, reg.public_train)
        self.assertNotIn(task, reg.validation)
        self.assertNotIn(task, reg.regression)

    def test_regression_suite_registration(self):
        reg = BenchmarkRegistry()
        task = _make_task()
        reg.register_task(task, "OFFLINE_CORE", "REGRESSION")
        self.assertIn(task, reg.regression)
        self.assertIn(task, reg.offline_core_suite)


class TestBenchmarkRunner(unittest.TestCase):
    def setUp(self):
        self.evaluator = Evaluator()

    def test_successful_task_pass(self):
        env = MockEnvironment(expected_action_type="mock_action")
        runner = BenchmarkRunner(env, self.evaluator)
        task = _make_task()

        def agent(e) -> Optional[Action]:
            return Action(step=1, action_type="mock_action")

        traces = runner.run_task(task, agent)
        self.assertEqual(len(traces), 1)
        self.assertTrue(traces[0].result["success"])
        self.assertIsNone(traces[0].failure)

    def test_wrong_action_classified(self):
        env = MockEnvironment(expected_action_type="mock_action")
        runner = BenchmarkRunner(env, self.evaluator)
        task = _make_task()

        def agent(e) -> Optional[Action]:
            return Action(step=1, action_type="wrong_action")

        traces = runner.run_task(task, agent)
        self.assertFalse(traces[0].result["success"])
        self.assertEqual(traces[0].failure.origin, FailureOrigin.MODEL_FAILURE.value)

    def test_tool_failure_classified(self):
        env = MockEnvironment(expected_action_type="mock_action", fail_action=True)
        runner = BenchmarkRunner(env, self.evaluator)
        task = _make_task()

        def agent(e) -> Optional[Action]:
            return Action(step=1, action_type="mock_action")

        traces = runner.run_task(task, agent)
        self.assertFalse(traces[0].result["success"])
        self.assertEqual(traces[0].failure.origin, FailureOrigin.TOOL_FAILURE.value)

    def test_invalid_trial_on_reset_failure(self):
        env = MockEnvironment(fail_reset=True)
        runner = BenchmarkRunner(env, self.evaluator)
        task = _make_task()

        def agent(e):
            return None

        traces = runner.run_task(task, agent)
        self.assertEqual(len(traces), 1)
        self.assertFalse(traces[0].result["success"])
        self.assertEqual(traces[0].failure.origin, FailureOrigin.INVALID_TRIAL.value)

    def test_repeated_trials_aggregation(self):
        """Alternating success/fail: 3 trials → success_rate = 0.33"""
        call_count = [0]

        class AlternatingEnv(MockEnvironment):
            def __init__(self):
                super().__init__(expected_action_type="mock_action")
                self._call = 0

            def reset(self):
                super().reset()
                self._call += 1

            def verify_state(self, expected):
                # Succeed only on odd trials
                return self._call % 2 == 1

        env = AlternatingEnv()
        runner = BenchmarkRunner(env, self.evaluator)
        task = _make_task(trial_count=3)

        def agent(e):
            return Action(step=1, action_type="mock_action")

        traces = runner.run_task(task, agent)
        self.assertEqual(len(traces), 3)
        sr = MetricsAggregator(traces).get_success_rate()
        self.assertAlmostEqual(sr, 2 / 3, places=2)

    def test_median_latency_computed(self):
        env = MockEnvironment()
        runner = BenchmarkRunner(env, self.evaluator)
        task = _make_task(trial_count=3)

        def agent(e):
            return None

        traces = runner.run_task(task, agent)
        agg = MetricsAggregator(traces)
        # Must return a non-negative float
        self.assertGreaterEqual(agg.get_median_latency(), 0.0)


class TestEnvironmentIsolation(unittest.TestCase):
    """Champion and Candidate environments must never share mutable state."""

    def test_champion_candidate_state_isolation(self):
        champion_env = MockEnvironment(expected_action_type="mock_action")
        candidate_env = MockEnvironment(expected_action_type="mock_action")
        evaluator = Evaluator()

        champion_runner = BenchmarkRunner(champion_env, evaluator)
        candidate_runner = BenchmarkRunner(candidate_env, evaluator)
        task = _make_task()

        def champion_agent(e):
            return Action(step=1, action_type="mock_action")

        def candidate_agent(e):
            return Action(step=1, action_type="mock_action")

        champion_traces = champion_runner.run_task(task, champion_agent, candidate_id="champion")
        candidate_traces = candidate_runner.run_task(task, candidate_agent, candidate_id="candidate")

        # Both should succeed independently
        self.assertTrue(champion_traces[0].result["success"])
        self.assertTrue(candidate_traces[0].result["success"])

        # Ensure observations lists are distinct objects
        self.assertIsNot(champion_traces[0].observations, candidate_traces[0].observations)


if __name__ == "__main__":
    unittest.main()
