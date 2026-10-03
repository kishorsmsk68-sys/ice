import unittest
from ice.lab.evaluation.evaluator import Evaluator, MetricsAggregator
from ice.lab.schema import TrajectoryTrace, Action, ActionResult
from ice.lab.evaluation.taxonomy import FailureCode, FailureOrigin

class TestEvaluator(unittest.TestCase):
    def setUp(self):
        self.evaluator = Evaluator()

    def test_tool_failure(self):
        trace = TrajectoryTrace(
            experiment_id="1", trial_id="1", task_id="1", candidate_id="1", model_version="1", environment_id="1"
        )
        trace.actions.append(Action(step=1, action_type="mock_action"))
        trace.tool_calls.append(ActionResult(status="ERROR", message="Playwright crashed"))
        
        self.evaluator.evaluate_trial(trace, expected_action_type="mock_action")
        
        self.assertIsNotNone(trace.failure)
        self.assertEqual(trace.failure.origin, FailureOrigin.TOOL_FAILURE.value)
        self.assertEqual(trace.failure.code, FailureCode.TOOL_FAILURE.value)

    def test_wrong_action_failure(self):
        trace = TrajectoryTrace(
            experiment_id="1", trial_id="1", task_id="1", candidate_id="1", model_version="1", environment_id="1"
        )
        trace.actions.append(Action(step=1, action_type="wrong_action"))
        trace.tool_calls.append(ActionResult(status="SUCCESS", message="ok"))
        
        self.evaluator.evaluate_trial(trace, expected_action_type="mock_action")
        
        self.assertIsNotNone(trace.failure)
        self.assertEqual(trace.failure.origin, FailureOrigin.MODEL_FAILURE.value)
        self.assertEqual(trace.failure.code, FailureCode.WRONG_ACTION.value)

    def test_verification_failure(self):
        trace = TrajectoryTrace(
            experiment_id="1", trial_id="1", task_id="1", candidate_id="1", model_version="1", environment_id="1"
        )
        trace.actions.append(Action(step=1, action_type="mock_action"))
        trace.tool_calls.append(ActionResult(status="SUCCESS", message="ok"))
        # trace.result["verified"] is False by default
        
        self.evaluator.evaluate_trial(trace, expected_action_type="mock_action")
        
        self.assertIsNotNone(trace.failure)
        self.assertEqual(trace.failure.origin, FailureOrigin.MODEL_FAILURE.value)
        self.assertEqual(trace.failure.code, FailureCode.VERIFICATION_FAILURE.value)

if __name__ == '__main__':
    unittest.main()
