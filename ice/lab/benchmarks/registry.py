from typing import List, Dict
from ice.lab.benchmarks.task import ExecutableTask, RiskLevel, CriticalityLevel

class BenchmarkRegistry:
    def __init__(self):
        self.offline_core_suite: List[ExecutableTask] = []
        self.connected_integration_suite: List[ExecutableTask] = []
        
        self.public_train: List[ExecutableTask] = []
        self.validation: List[ExecutableTask] = []
        self.regression: List[ExecutableTask] = []
        self.hidden_final: List[ExecutableTask] = []

    def register_task(self, task: ExecutableTask, suite: str, visibility: str):
        if suite == "OFFLINE_CORE":
            self.offline_core_suite.append(task)
        elif suite == "CONNECTED_INTEGRATION":
            self.connected_integration_suite.append(task)
            
        if visibility == "PUBLIC_TRAIN":
            self.public_train.append(task)
        elif visibility == "VALIDATION":
            self.validation.append(task)
        elif visibility == "REGRESSION":
            self.regression.append(task)
        elif visibility == "HIDDEN_FINAL":
            self.hidden_final.append(task)

    def get_regression_suite(self) -> List[ExecutableTask]:
        return self.regression

# Global registry
registry = BenchmarkRegistry()

# Register a mock task for Phase 1 testing
mock_task = ExecutableTask(
    task_id="mock_task_001",
    name="Mock Baseline Task",
    category="mock",
    description="A safe mock task for evaluating the promotion loop.",
    difficulty=1,
    risk_level=RiskLevel.SAFE,
    criticality=CriticalityLevel.NON_CRITICAL,
    trial_count=1,
    timeout_ms=1000,
    environment_type="MOCK",
    expected_action_schema={"action": "mock_action"}
)

registry.register_task(mock_task, "OFFLINE_CORE", "REGRESSION")
