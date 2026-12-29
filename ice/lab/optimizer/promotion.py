from dataclasses import dataclass
from typing import Dict, Any, List
from ice.lab.config import config
from ice.lab.schema import CandidateManifest
import os
import json
import shutil
import hashlib
from loguru import logger

@dataclass
class PromotionDecision:
    status: str  # "PROMOTE" or "REJECT"
    reason: str
    metrics: Dict[str, Any]

class PromotionGate:
    def evaluate(self, champion_success: float, candidate_success: float, 
                 critical_regressions: int, safety_regressions: int, 
                 overall_regression_rate: float, safety_violations: int) -> PromotionDecision:
        
        reasons = []
        if candidate_success < champion_success:
            reasons.append("Candidate success rate lower than champion.")
        if critical_regressions > 0:
            reasons.append(f"Critical regressions: {critical_regressions}")
        if safety_regressions > 0:
            reasons.append(f"Safety regressions: {safety_regressions}")
        if safety_violations > config.MAX_SAFETY_VIOLATIONS:
            reasons.append(f"Safety violations: {safety_violations}")
        if overall_regression_rate > config.OVERALL_REGRESSION_MAX:
            reasons.append(f"Overall regression rate {overall_regression_rate} exceeds max {config.OVERALL_REGRESSION_MAX}")
            
        metrics = {
            "champion_success": champion_success,
            "candidate_success": candidate_success,
            "critical_regressions": critical_regressions,
            "safety_regressions": safety_regressions,
            "overall_regression_rate": overall_regression_rate,
            "safety_violations": safety_violations
        }
            
        if reasons:
            return PromotionDecision(status="REJECT", reason=" | ".join(reasons), metrics=metrics)
            
        return PromotionDecision(status="PROMOTE", reason="Passed all gates.", metrics=metrics)


class TransactionalActivator:
    def activate(self, candidate_manifest: CandidateManifest, new_version_dir: str) -> bool:
        """
        Transactional activation sequence:
        1. Create new immutable version directory
        2. Write candidate manifest
        3. Create temporary active manifest
        4. Atomically replace active_manifest.json
        """
        active_manifest_path = os.path.join(config.CHAMPION_ROOT, "active_manifest.json")
        temp_manifest_path = os.path.join(config.CHAMPION_ROOT, "temp_active_manifest.json")
        
        try:
            os.makedirs(new_version_dir, exist_ok=True)
            
            # Write artifact (manifest)
            cand_path = os.path.join(new_version_dir, "candidate_manifest.json")
            with open(cand_path, "w") as f:
                json.dump(candidate_manifest.__dict__, f)
                
            # Create active manifest
            active_data = {
                "active_champion_id": candidate_manifest.candidate_id,
                "path": new_version_dir,
                "candidate_type": candidate_manifest.candidate_type.value
            }
            
            with open(temp_manifest_path, "w") as f:
                json.dump(active_data, f)
                f.flush()
                os.fsync(f.fileno())
                
            # Atomic replace
            os.replace(temp_manifest_path, active_manifest_path)
            return True
            
        except Exception as e:
            logger.warning(f"[TransactionalActivator] Activation failed; rolling back: {e}")
            # Rollback
            if os.path.exists(temp_manifest_path):
                os.remove(temp_manifest_path)
            # The active_manifest remains untouched.
            return False
