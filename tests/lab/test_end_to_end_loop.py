import unittest
from ice.lab.benchmarks.registry import registry, mock_task
from ice.lab.benchmarks.runner import BenchmarkRunner
from ice.lab.environment.mock import MockEnvironment
from ice.lab.evaluation.evaluator import Evaluator, MetricsAggregator
from ice.lab.optimizer.promotion import PromotionGate, TransactionalActivator
from ice.lab.schema import Action, CandidateManifest, CandidateType
from pathlib import Path
import os
import shutil

class TestEndToEndLoop(unittest.TestCase):
    def setUp(self):
        self.test_dir = str(Path(__file__).resolve().parents[2] / "models" / "champions_e2e")
        from ice.lab.config import config
        config.CHAMPION_ROOT = self.test_dir
        os.makedirs(self.test_dir, exist_ok=True)
        with open(os.path.join(self.test_dir, "active_manifest.json"), "w") as f:
            f.write('{"active_champion_id": "v0"}')

    def tearDown(self):
        if os.path.exists(self.test_dir):
            shutil.rmtree(self.test_dir)

    def test_e2e_successful_promotion(self):
        env = MockEnvironment(expected_action_type="mock_action")
        evaluator = Evaluator()
        runner = BenchmarkRunner(env, evaluator)

        # Champion (Fails the task)
        def champion_agent(env):
            return Action(step=1, action_type="wrong_action")
        
        champion_traces = runner.run_task(mock_task, champion_agent, candidate_id="champion-v0")
        champion_success = MetricsAggregator(champion_traces).get_success_rate()
        
        self.assertEqual(champion_success, 0.0)

        # Candidate (Passes the task)
        def candidate_agent(env):
            return Action(step=1, action_type="mock_action")
        
        candidate_traces = runner.run_task(mock_task, candidate_agent, candidate_id="cand-1")
        candidate_success = MetricsAggregator(candidate_traces).get_success_rate()
        
        self.assertEqual(candidate_success, 1.0)
        
        # Promotion Gate
        gate = PromotionGate()
        decision = gate.evaluate(
            champion_success=champion_success,
            candidate_success=candidate_success,
            critical_regressions=0,
            safety_regressions=0,
            overall_regression_rate=0.0,
            safety_violations=0
        )
        self.assertEqual(decision.status, "PROMOTE")
        
        # Activation
        manifest = CandidateManifest(
            candidate_id="cand-1",
            candidate_type=CandidateType.MOCK,
            parent_champion_id="champion-v0",
            created_at="2026-08-18",
            description="Mock candidate"
        )
        activator = TransactionalActivator()
        success = activator.activate(manifest, os.path.join(self.test_dir, "v1"))
        self.assertTrue(success)

if __name__ == '__main__':
    unittest.main()
