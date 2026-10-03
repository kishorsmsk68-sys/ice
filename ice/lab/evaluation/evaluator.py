from typing import List
from ice.lab.schema import TrajectoryTrace, FailureTaxonomy
from ice.lab.evaluation.taxonomy import FailureCode, FailureOrigin, classify_failure
import statistics

class Evaluator:
    def evaluate_trial(self, trace: TrajectoryTrace, expected_action_type: str) -> None:
        """Evaluate a single trajectory and update its result and failure properties."""
        if not trace.result.get("verified", False):
            # Check for infrastructure failure
            for tc in trace.tool_calls:
                if tc.status == "ERROR":
                    trace.failure = classify_failure(FailureCode.TOOL_FAILURE, FailureOrigin.TOOL_FAILURE, tc.message)
                    return
            
            # Check if action was even correct
            action_types = [a.action_type for a in trace.actions]
            if not action_types:
                trace.failure = classify_failure(FailureCode.TIMEOUT, FailureOrigin.MODEL_FAILURE, "No action produced")
            elif expected_action_type not in action_types:
                trace.failure = classify_failure(FailureCode.WRONG_ACTION, FailureOrigin.MODEL_FAILURE, f"Expected {expected_action_type}")
            else:
                trace.failure = classify_failure(FailureCode.VERIFICATION_FAILURE, FailureOrigin.MODEL_FAILURE, "Actions executed but state not reached")
        else:
            trace.failure = None

class MetricsAggregator:
    def __init__(self, trials: List[TrajectoryTrace]):
        self.trials = trials
        
    def get_success_rate(self) -> float:
        if not self.trials:
            return 0.0
        successes = sum(1 for t in self.trials if t.result.get("success", False))
        return successes / len(self.trials)
        
    def get_median_latency(self) -> float:
        if not self.trials:
            return 0.0
        latencies = [t.metrics.elapsed_ms for t in self.trials]
        return statistics.median(latencies)
