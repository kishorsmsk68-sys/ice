import unittest
from ice.lab.optimizer.promotion import TransactionalActivator
from ice.lab.schema import CandidateManifest, CandidateType
from pathlib import Path
import os
import shutil

class TestRollbackTransactions(unittest.TestCase):
    def setUp(self):
        self.activator = TransactionalActivator()
        self.test_dir = str(Path(__file__).resolve().parents[2] / "models" / "champions_test_rollback")
        from ice.lab.config import config
        config.CHAMPION_ROOT = self.test_dir
        os.makedirs(self.test_dir, exist_ok=True)
        
        self.active_manifest_path = os.path.join(self.test_dir, "active_manifest.json")
        with open(self.active_manifest_path, "w") as f:
            f.write('{"active_champion_id": "v0"}')

    def tearDown(self):
        if os.path.exists(self.test_dir):
            shutil.rmtree(self.test_dir)

    def test_copy_failure_rollback(self):
        # Simulate an exception during the activation (e.g. invalid path or permission)
        # We can intentionally sabotage the new_dir path by giving it a bad path
        manifest = CandidateManifest(
            candidate_id="cand-fail",
            candidate_type=CandidateType.MOCK,
            parent_champion_id="v0",
            created_at="2026-08-18",
            description="Mock candidate"
        )
        
        from unittest.mock import patch

        # Cross-platform failure simulation (independent of OS filename rules)
        bad_dir = os.path.join(self.test_dir, "v1_fail")
        with patch("ice.lab.optimizer.promotion.os.makedirs", side_effect=OSError("disk full")):
            success = self.activator.activate(manifest, bad_dir)
        
        # It should fail and rollback
        self.assertFalse(success)
        
        # The active_manifest.json should remain v0
        with open(self.active_manifest_path, "r") as f:
            content = f.read()
            self.assertIn("v0", content)
            self.assertNotIn("cand-fail", content)
            
        # Ensure temp manifest was cleaned up if it was created
        temp_manifest_path = os.path.join(self.test_dir, "temp_active_manifest.json")
        self.assertFalse(os.path.exists(temp_manifest_path))

if __name__ == '__main__':
    unittest.main()
