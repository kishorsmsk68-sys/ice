from typing import Optional, Dict, Any, List
from ice.lab.schema import ObservationSnapshot, Action, ActionResult, TrajectoryTrace, TrajectoryMetrics
from ice.lab.environment.base import Environment

class MockEnvironment(Environment):
    def __init__(self, fail_reset: bool = False, fail_cleanup: bool = False, 
                 fail_action: bool = False, expected_action_type: str = "mock_action"):
        self.fail_reset = fail_reset
        self.fail_cleanup = fail_cleanup
        self.fail_action = fail_action
        self.expected_action_type = expected_action_type
        
        self.is_reset = False
        self.is_cleaned_up = False
        self.step_count = 0
        
        self.observations: List[ObservationSnapshot] = []
        self.actions: List[Action] = []
        self.tool_calls: List[ActionResult] = []
        self._target_reached = False

    def reset(self) -> None:
        if self.fail_reset:
            raise RuntimeError("Mock environment failed to reset (INVALID_TRIAL)")
        self.is_reset = True
        self.step_count = 0
        self.observations.clear()
        self.actions.clear()
        self.tool_calls.clear()
        self._target_reached = False

    def observe(self) -> ObservationSnapshot:
        self.step_count += 1
        obs = ObservationSnapshot(
            step=self.step_count,
            active_window="MockWindow",
            process="mock.exe",
            focused_control="MockButton",
            observation_id=f"obs-{self.step_count}"
        )
        self.observations.append(obs)
        return obs

    def execute_action(self, action: Action, approval_token: Optional[str] = None) -> ActionResult:
        self.actions.append(action)
        if self.fail_action:
            res = ActionResult(status="ERROR", message="Tool execution failed internally")
        elif action.action_type == self.expected_action_type:
            res = ActionResult(status="SUCCESS", message="Action executed successfully")
            self._target_reached = True
        else:
            res = ActionResult(status="SUCCESS", message="Action executed but not expected")
        
        self.tool_calls.append(res)
        return res

    def verify_state(self, expected_postconditions: Dict[str, Any]) -> bool:
        # Mock verification purely based on whether the expected action was triggered
        return self._target_reached

    def collect_trace(self) -> TrajectoryTrace:
        return TrajectoryTrace(
            experiment_id="mock-exp",
            trial_id="mock-trial",
            task_id="mock-task",
            candidate_id="mock-candidate",
            model_version="v0",
            environment_id="mock-env",
            observations=list(self.observations),
            actions=list(self.actions),
            tool_calls=list(self.tool_calls),
            metrics=TrajectoryMetrics(elapsed_ms=100, total_actions=len(self.actions))
        )

    def cleanup(self) -> None:
        if self.fail_cleanup:
            raise RuntimeError("Mock environment failed to cleanup (ENVIRONMENT_FAILURE)")
        self.is_cleaned_up = True
