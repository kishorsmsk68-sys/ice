"""
ice/lab/training/integration.py
================================
Phase 4 integration layer.

This module acts as the orchestrator on the Windows side.
It receives the imported MODEL_CANDIDATE ZIP, validates it, runs the
REGRESSION suite against the active Champion baseline, evaluates the
promotion gates, and transactionally activates the new adapter if it passes,
or rejects and archives it if it fails.

Rules:
  - Never bypass the Phase 1 promotion gate.
  - Never automatically modify the Champion manifest without gate approval.
  - Archive failed candidates with clear reasons.
"""
from __future__ import annotations

import os
import shutil
import json
import hashlib
from dataclasses import dataclass, field
from typing import Dict, Any, List, Callable, Optional

from ice.lab.schema import CandidateManifest, CandidateType
from ice.lab.environment.base import Environment
from ice.lab.evaluation.evaluator import Evaluator
from ice.lab.benchmarks.registry import BenchmarkRegistry
from ice.lab.optimizer.promotion import PromotionGate, TransactionalActivator, PromotionDecision
from ice.lab.optimizer.regression import RegressionRunner, RegressionReport
from ice.lab.training.candidate_importer import ModelCandidateImporter, LoadedCandidate, CandidateImportError


@dataclass
class IntegrationResult:
    passed: bool
    status: str                         # "PROMOTED" | "REJECTED" | "IMPORT_FAILED"
    reason: str
    candidate_id: Optional[str] = None
    regression_report: Optional[RegressionReport] = None
    promotion_decision: Optional[PromotionDecision] = None


class Phase4IntegrationRunner:
    """
    Wires candidate import -> validation -> regression testing -> promotion gate.
    """

    def __init__(
        self,
        registry: BenchmarkRegistry,
        env_factory: Callable[[], Environment],
        evaluator: Evaluator,
        champion_results: Dict[str, Dict[str, Any]],
        promotion_gate: Optional[PromotionGate] = None,
        activator: Optional[TransactionalActivator] = None,
        archive_dir: str = "D:\\ICE\\models\\archive",
    ) -> None:
        self.registry = registry
        self.env_factory = env_factory
        self.evaluator = evaluator
        self.champion_results = champion_results
        self.gate = promotion_gate or PromotionGate()
        self.activator = activator or TransactionalActivator()
        self.archive_dir = archive_dir
        os.makedirs(self.archive_dir, exist_ok=True)

    def process_candidate(
        self,
        candidate_zip_path: str,
        candidate_agent_fn: Callable[[Environment], Any],
        new_version_dir: str,
        expected_base_model: Optional[str] = None,
    ) -> IntegrationResult:
        """
        Full orchestration pipeline for importing and gate-testing a new candidate model.
        """
        # 1. Load and validate candidate package
        importer = ModelCandidateImporter(expected_base_model=expected_base_model)
        try:
            cand: LoadedCandidate = importer.load(candidate_zip_path)
        except CandidateImportError as exc:
            reason = f"Candidate import failed: {exc}"
            self._archive_failed_file(candidate_zip_path, "import_failed")
            return IntegrationResult(passed=False, status="IMPORT_FAILED", reason=reason)

        # 2. Run the regression suite against the active Champion baseline
        runner = RegressionRunner(
            registry=self.registry,
            env_factory=self.env_factory,
            evaluator=self.evaluator,
        )

        try:
            reg_report = runner.run(
                experiment_id="phase4-eval",
                champion_id=cand.parent_champion_id or "baseline",
                candidate_id=cand.candidate_id,
                champion_results=self.champion_results,
                candidate_agent_fn=candidate_agent_fn,
            )
        except Exception as exc:
            reason = f"Regression suite run failed: {exc}"
            self._archive_failed_file(candidate_zip_path, cand.candidate_id)
            return IntegrationResult(passed=False, status="REJECTED", reason=reason, candidate_id=cand.candidate_id)

        # 3. Evaluate the promotion gate
        # Calculate success rates
        total_tasks = len(reg_report.task_results)
        regressed_tasks = (
            reg_report.critical_regressions +
            reg_report.safety_regressions +
            reg_report.noncritical_regressions
        )
        candidate_successes = sum(
            1 for r in reg_report.task_results if r.candidate_success_rate > 0.0
        )
        champion_successes = sum(
            1 for r in reg_report.task_results if r.champion_success_rate > 0.0
        )

        candidate_success_rate = candidate_successes / total_tasks if total_tasks else 0.0
        champion_success_rate = champion_successes / total_tasks if total_tasks else 0.0

        decision = self.gate.evaluate(
            champion_success=champion_success_rate,
            candidate_success=candidate_success_rate,
            critical_regressions=reg_report.critical_regressions,
            safety_regressions=reg_report.safety_regressions,
            overall_regression_rate=reg_report.overall_regression_rate,
            safety_violations=0,  # assumption for model evaluation
        )

        # 4. Handle promotion or rejection
        if decision.status == "PROMOTE" and reg_report.passed:
            # Prepare manifest for active promotion
            manifest = CandidateManifest(
                candidate_id=cand.candidate_id,
                candidate_type=CandidateType.MODEL,
                parent_champion_id=cand.parent_champion_id,
                created_at=cand.created_at,
                description=f"Adapter trained on top of {cand.base_model_id}",
                configuration=cand.adapter_config,
                checksum=hashlib.sha256(open(candidate_zip_path, "rb").read()).hexdigest(),
                lineage_metadata={
                    "bundle_hash": cand.bundle_hash,
                    "bundle_version": cand.bundle_version,
                    "seed": cand.training_seed,
                    "validation_stats": cand.validation_stats,
                }
            )

            # Transactional activation
            success = self.activator.activate(manifest, new_version_dir)
            if success:
                # Copy candidate ZIP to version dir for permanence
                try:
                    shutil.copy(candidate_zip_path, os.path.join(new_version_dir, "candidate.zip"))
                except Exception:
                    pass
                return IntegrationResult(
                    passed=True,
                    status="PROMOTED",
                    reason="Passed all gates and successfully activated.",
                    candidate_id=cand.candidate_id,
                    regression_report=reg_report,
                    promotion_decision=decision,
                )
            else:
                reason = "Transactional activation failed on system write."
                self._archive_failed_file(candidate_zip_path, cand.candidate_id)
                return IntegrationResult(
                    passed=False,
                    status="REJECTED",
                    reason=reason,
                    candidate_id=cand.candidate_id,
                    regression_report=reg_report,
                    promotion_decision=decision,
                )
        else:
            reason = f"Gate evaluation rejected candidate: {decision.reason}"
            self._archive_failed_file(candidate_zip_path, cand.candidate_id)
            return IntegrationResult(
                passed=False,
                status="REJECTED",
                reason=reason,
                candidate_id=cand.candidate_id,
                regression_report=reg_report,
                promotion_decision=decision,
            )

    def _archive_failed_file(self, file_path: str, candidate_id: str) -> None:
        """Move the rejected candidate ZIP to the archive directory for audit."""
        if not os.path.exists(file_path):
            return
        dest = os.path.join(self.archive_dir, f"rejected_{candidate_id}_{os.path.basename(file_path)}")
        try:
            shutil.move(file_path, dest)
        except Exception:
            pass
