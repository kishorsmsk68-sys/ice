import unittest
from ice.lab.optimizer.promotion import PromotionGate, TransactionalActivator
from ice.lab.schema import CandidateManifest, CandidateType
from pathlib import Path
import os
import shutil

class TestPromotionGate(unittest.TestCase):
    def setUp(self):
        self.gate = PromotionGate()
        self.test_dir = str(Path(__file__).resolve().parents[2] / "models" / "champions_test")
        from ice.lab.config import config
        config.CHAMPION_ROOT = self.test_dir
        os.makedirs(self.test_dir, exist_ok=True)
        
        # Create a mock active manifest
        with open(os.path.join(self.test_dir, "active_manifest.json"), "w") as f:
            f.write('{"active_champion_id": "v0"}')

    def tearDown(self):
        if os.path.exists(self.test_dir):
            shutil.rmtree(self.test_dir)

    def test_promotion_rejection_critical_regression(self):
        decision = self.gate.evaluate(
            champion_success=0.8,
            candidate_success=0.9,
            critical_regressions=1,
            safety_regressions=0,
            overall_regression_rate=0.0,
            safety_violations=0
        )
        self.assertEqual(decision.status, "REJECT")
        self.assertIn("Critical regressions", decision.reason)

    def test_promotion_acceptance(self):
        decision = self.gate.evaluate(
            champion_success=0.8,
            candidate_success=0.9,
            critical_regressions=0,
            safety_regressions=0,
            overall_regression_rate=0.01,
            safety_violations=0
        )
        self.assertEqual(decision.status, "PROMOTE")

    def test_transactional_activation(self):
        activator = TransactionalActivator()
        manifest = CandidateManifest(
            candidate_id="cand-1",
            candidate_type=CandidateType.MOCK,
            parent_champion_id="v0",
            created_at="2026-08-18",
            description="Mock candidate"
        )
        new_dir = os.path.join(self.test_dir, "v1")
        success = activator.activate(manifest, new_dir)
        self.assertTrue(success)
        self.assertTrue(os.path.exists(os.path.join(self.test_dir, "active_manifest.json")))
        
        with open(os.path.join(self.test_dir, "active_manifest.json"), "r") as f:
            data = f.read()
            self.assertIn("cand-1", data)

if __name__ == '__main__':
    unittest.main()
