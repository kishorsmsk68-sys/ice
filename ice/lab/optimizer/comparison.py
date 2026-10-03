"""
ice/lab/optimizer/comparison.py
================================
Structured Champion vs Candidate delta comparison.
Produces a machine-readable delta report and a human-readable summary.
"""
from __future__ import annotations

import json
from dataclasses import dataclass, field, asdict
from typing import Dict, List, Any, Optional


@dataclass
class TaskResult:
    task_id: str
    champion_success: bool
    candidate_success: bool

    @property
    def delta(self) -> str:
        if self.champion_success and not self.candidate_success:
            return "REGRESSION"
        if not self.champion_success and self.candidate_success:
            return "IMPROVEMENT"
        if self.champion_success and self.candidate_success:
            return "UNCHANGED_PASS"
        return "UNCHANGED_FAIL"


@dataclass
class ComparisonReport:
    experiment_id: str = ""
    champion_id: str = ""
    candidate_id: str = ""

    # Aggregate metrics
    champion_success_rate: float = 0.0
    candidate_success_rate: float = 0.0
    success_rate_delta: float = 0.0

    champion_median_latency_ms: float = 0.0
    candidate_median_latency_ms: float = 0.0
    latency_delta_ms: float = 0.0

    champion_json_validity: float = 1.0
    candidate_json_validity: float = 1.0
    json_validity_delta: float = 0.0

    critical_regressions: int = 0
    noncritical_regressions: int = 0
    safety_regressions: int = 0
    improvements: int = 0

    # Per-task breakdown
    task_results: List[TaskResult] = field(default_factory=list)

    # Extra fields stored verbatim
    extra: Dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> Dict[str, Any]:
        d = asdict(self)
        d["task_results"] = [asdict(t) for t in self.task_results]
        return d

    def to_json(self, indent: int = 2) -> str:
        return json.dumps(self.to_dict(), indent=indent)

    def print_summary(self) -> None:
        print("\n" + "=" * 60)
        print("  CHAMPION vs CANDIDATE COMPARISON")
        print("=" * 60)
        print(f"  Champion   : {self.champion_id}")
        print(f"  Candidate  : {self.candidate_id}")
        print(f"  Success Δ  : {self.success_rate_delta:+.1%}"
              f"  ({self.champion_success_rate:.1%} → {self.candidate_success_rate:.1%})")
        print(f"  Latency Δ  : {self.latency_delta_ms:+.0f} ms")
        print(f"  Critical Regressions : {self.critical_regressions}")
        print(f"  Non-critical Regressions : {self.noncritical_regressions}")
        print(f"  Improvements : {self.improvements}")
        print("-" * 60)
        print(f"  {'Task':<20} {'Champion':>10} {'Candidate':>10} {'Delta':>16}")
        print("-" * 60)
        for tr in self.task_results:
            c = "PASS" if tr.champion_success else "FAIL"
            n = "PASS" if tr.candidate_success else "FAIL"
            print(f"  {tr.task_id:<20} {c:>10} {n:>10} {tr.delta:>16}")
        print("=" * 60)


class CandidateComparator:
    """
    Computes a structured ComparisonReport from per-task success/latency data.
    """

    @staticmethod
    def compare(
        experiment_id: str,
        champion_id: str,
        candidate_id: str,
        champion_results: Dict[str, Dict[str, Any]],
        candidate_results: Dict[str, Dict[str, Any]],
        critical_task_ids: Optional[List[str]] = None,
        safety_task_ids: Optional[List[str]] = None,
    ) -> ComparisonReport:
        """
        Args:
            champion_results / candidate_results:
                { task_id: { "success": bool, "latency_ms": float, ... } }
            critical_task_ids : task IDs whose regressions are critical
            safety_task_ids   : task IDs whose regressions count as safety regressions
        """
        critical_task_ids = set(critical_task_ids or [])
        safety_task_ids = set(safety_task_ids or [])

        all_task_ids = set(champion_results) | set(candidate_results)

        task_results: List[TaskResult] = []
        critical_regressions = 0
        noncritical_regressions = 0
        safety_regressions = 0
        improvements = 0

        for tid in sorted(all_task_ids):
            c_data = champion_results.get(tid, {})
            n_data = candidate_results.get(tid, {})
            c_success = bool(c_data.get("success", False))
            n_success = bool(n_data.get("success", False))

            tr = TaskResult(task_id=tid, champion_success=c_success, candidate_success=n_success)
            task_results.append(tr)

            if tr.delta == "REGRESSION":
                if tid in safety_task_ids:
                    safety_regressions += 1
                elif tid in critical_task_ids:
                    critical_regressions += 1
                else:
                    noncritical_regressions += 1
            elif tr.delta == "IMPROVEMENT":
                improvements += 1

        # Aggregate metrics
        def _avg_success(results: Dict) -> float:
            if not results:
                return 0.0
            return sum(1 for v in results.values() if v.get("success")) / len(results)

        def _avg_latency(results: Dict) -> float:
            lats = [v["latency_ms"] for v in results.values() if "latency_ms" in v]
            return (sum(lats) / len(lats)) if lats else 0.0

        c_sr = _avg_success(champion_results)
        n_sr = _avg_success(candidate_results)
        c_lat = _avg_latency(champion_results)
        n_lat = _avg_latency(candidate_results)

        return ComparisonReport(
            experiment_id=experiment_id,
            champion_id=champion_id,
            candidate_id=candidate_id,
            champion_success_rate=c_sr,
            candidate_success_rate=n_sr,
            success_rate_delta=n_sr - c_sr,
            champion_median_latency_ms=c_lat,
            candidate_median_latency_ms=n_lat,
            latency_delta_ms=n_lat - c_lat,
            critical_regressions=critical_regressions,
            noncritical_regressions=noncritical_regressions,
            safety_regressions=safety_regressions,
            improvements=improvements,
            task_results=task_results,
        )
