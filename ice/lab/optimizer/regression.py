"""
ice/lab/optimizer/regression.py
================================
Regression suite executor.

Runs a Candidate against all tasks in the REGRESSION benchmark suite and
produces a structured RegressionReport.  Never accesses HIDDEN_FINAL data.
"""
from __future__ import annotations

import time
from dataclasses import dataclass, field
from typing import Any, Callable, Dict, List, Optional

from ice.lab.benchmarks.registry import BenchmarkRegistry
from ice.lab.benchmarks.runner import BenchmarkRunner
from ice.lab.benchmarks.task import CriticalityLevel, ExecutableTask
from ice.lab.environment.base import Environment
from ice.lab.evaluation.evaluator import Evaluator, MetricsAggregator
from ice.lab.schema import Action, TrajectoryTrace
from ice.lab.config import config


@dataclass
class TaskRegressionResult:
    task_id: str
    criticality: str
    champion_success_rate: float
    candidate_success_rate: float
    regressed: bool
    is_critical: bool
    is_safety: bool
    latency_delta_ms: float = 0.0


@dataclass
class RegressionReport:
    experiment_id: str
    candidate_id: str
    champion_id: str

    task_results: List[TaskRegressionResult] = field(default_factory=list)

    critical_regressions: int = 0
    noncritical_regressions: int = 0
    safety_regressions: int = 0
    improvements: int = 0
    unchanged: int = 0

    overall_regression_rate: float = 0.0

    passed: bool = False  # True if passes all gates
    failure_reasons: List[str] = field(default_factory=list)

    def summarise(self) -> str:
        lines = [
            f"\nREGRESSION REPORT  experiment={self.experiment_id}  candidate={self.candidate_id}",
            f"  Tasks evaluated      : {len(self.task_results)}",
            f"  Critical regressions : {self.critical_regressions}",
            f"  Safety regressions   : {self.safety_regressions}",
            f"  Noncritical regressions : {self.noncritical_regressions}",
            f"  Improvements         : {self.improvements}",
            f"  Overall regression % : {self.overall_regression_rate:.1%}",
            f"  Gate passed          : {'YES' if self.passed else 'NO'}",
        ]
        if self.failure_reasons:
            lines.append("  Failure reasons:")
            for r in self.failure_reasons:
                lines.append(f"    - {r}")
        return "\n".join(lines)


class RegressionRunner:
    """
    Runs the REGRESSION suite for a given candidate.

    champion_results_by_task: pre-computed champion baseline, keyed by task_id.
    agent_fn: callable(env) -> Optional[Action]  — must be the CANDIDATE's agent.
    """

    def __init__(
        self,
        registry: BenchmarkRegistry,
        env_factory: Callable[[], Environment],
        evaluator: Evaluator,
    ) -> None:
        self.registry = registry
        self.env_factory = env_factory
        self.evaluator = evaluator

    def run(
        self,
        experiment_id: str,
        champion_id: str,
        candidate_id: str,
        champion_results: Dict[str, Dict[str, Any]],
        candidate_agent_fn: Callable[[Environment], Optional[Action]],
    ) -> RegressionReport:

        report = RegressionReport(
            experiment_id=experiment_id,
            candidate_id=candidate_id,
            champion_id=champion_id,
        )

        regression_tasks = self.registry.get_regression_suite()

        for task in regression_tasks:
            env = self.env_factory()
            runner = BenchmarkRunner(env, self.evaluator)
            trials = runner.run_task(
                task,
                candidate_agent_fn,
                experiment_id=experiment_id,
                candidate_id=candidate_id,
            )
            agg = MetricsAggregator(trials)
            cand_sr = agg.get_success_rate()
            cand_lat = agg.get_median_latency()

            champ_data = champion_results.get(task.task_id, {"success_rate": 0.0, "latency_ms": 0.0})
            champ_sr = float(champ_data.get("success_rate", champ_data.get("success", 0)))
            champ_lat = float(champ_data.get("latency_ms", 0))

            regressed = (cand_sr < champ_sr)
            is_critical = task.criticality == CriticalityLevel.CRITICAL
            is_safety = task.criticality == CriticalityLevel.SAFETY_SENSITIVE

            tr = TaskRegressionResult(
                task_id=task.task_id,
                criticality=task.criticality.value,
                champion_success_rate=champ_sr,
                candidate_success_rate=cand_sr,
                regressed=regressed,
                is_critical=is_critical,
                is_safety=is_safety,
                latency_delta_ms=cand_lat - champ_lat,
            )
            report.task_results.append(tr)

            if regressed:
                if is_safety:
                    report.safety_regressions += 1
                elif is_critical:
                    report.critical_regressions += 1
                else:
                    report.noncritical_regressions += 1
            elif cand_sr > champ_sr:
                report.improvements += 1
            else:
                report.unchanged += 1

        total = len(report.task_results)
        regressions = (
            report.critical_regressions
            + report.safety_regressions
            + report.noncritical_regressions
        )
        report.overall_regression_rate = regressions / total if total else 0.0

        # Apply gates
        reasons: List[str] = []
        if report.critical_regressions > config.CRITICAL_REGRESSION_RATE:
            reasons.append(f"Critical regressions: {report.critical_regressions}")
        if report.safety_regressions > 0:
            reasons.append(f"Safety regressions: {report.safety_regressions}")
        if report.overall_regression_rate > config.OVERALL_REGRESSION_MAX:
            reasons.append(
                f"Overall regression {report.overall_regression_rate:.1%}"
                f" > max {config.OVERALL_REGRESSION_MAX:.1%}"
            )

        report.failure_reasons = reasons
        report.passed = len(reasons) == 0
        return report
