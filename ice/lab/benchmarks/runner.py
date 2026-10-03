from typing import List, Callable, Optional
from ice.lab.benchmarks.task import ExecutableTask
from ice.lab.environment.base import Environment
from ice.lab.schema import TrajectoryTrace, Action
from ice.lab.evaluation.evaluator import Evaluator

class BenchmarkRunner:
    def __init__(self, env: Environment, evaluator: Evaluator):
        self.env = env
        self.evaluator = evaluator

    def run_task(self, task: ExecutableTask, 
                 agent_fn: Callable[[Environment], Optional[Action]], 
                 experiment_id: str = "exp-0",
                 candidate_id: str = "champion") -> List[TrajectoryTrace]:
        
        trials = []
        for trial_idx in range(task.trial_count):
            try:
                # 1. Reset
                task.reset_environment(self.env)
                
                # 2. Preconditions
                if not task.check_preconditions(self.env):
                    raise RuntimeError("Preconditions failed")
                    
                # 3. Execute
                # Basic mock loop: Observe -> Decide -> Act
                self.env.observe()
                action = agent_fn(self.env)
                if action:
                    self.env.execute_action(action)
                    self.env.observe()
                    
                # 4. Verify
                is_verified = task.verify_postconditions(self.env)
                
                # 5. Trace
                trace = self.env.collect_trace()
                trace.experiment_id = experiment_id
                trace.trial_id = f"trial-{trial_idx}"
                trace.task_id = task.task_id
                trace.candidate_id = candidate_id
                
                trace.result["verified"] = is_verified
                trace.result["success"] = is_verified
                
                # Evaluate failure taxonomy if any
                self.evaluator.evaluate_trial(trace, task.expected_action_schema.get("action", ""))
                
                trials.append(trace)
                
            except Exception as e:
                # Handle reset/precondition/cleanup failures
                trace = TrajectoryTrace(
                    experiment_id=experiment_id,
                    trial_id=f"trial-{trial_idx}",
                    task_id=task.task_id,
                    candidate_id=candidate_id,
                    model_version="",
                    environment_id="env-1",
                    result={"success": False, "verified": False}
                )
                from ice.lab.evaluation.taxonomy import classify_failure, FailureCode, FailureOrigin
                trace.failure = classify_failure(FailureCode.RECOVERY_FAILURE, FailureOrigin.INVALID_TRIAL, str(e))
                trials.append(trace)
            finally:
                # 6. Cleanup
                task.cleanup_environment(self.env)
                
        return trials
