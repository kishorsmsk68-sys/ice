from abc import ABC, abstractmethod
from typing import Optional, Dict, Any
from ice.lab.schema import ObservationSnapshot, Action, ActionResult, TrajectoryTrace

class Environment(ABC):
    @abstractmethod
    def reset(self) -> None:
        """Reset the environment to a clean state. Fails if impossible."""
        pass

    @abstractmethod
    def observe(self) -> ObservationSnapshot:
        """Capture the current state of the environment."""
        pass

    @abstractmethod
    def execute_action(self, action: Action, approval_token: Optional[str] = None) -> ActionResult:
        """Execute an action, optionally requiring an approval token for risky tasks."""
        pass

    @abstractmethod
    def verify_state(self, expected_postconditions: Dict[str, Any]) -> bool:
        """Verify if the environment reached the expected state."""
        pass

    @abstractmethod
    def collect_trace(self) -> TrajectoryTrace:
        """Compile and return the trace of observations, actions, and results."""
        pass

    @abstractmethod
    def cleanup(self) -> None:
        """Clean up disposable resources, processes, or files created during the trial."""
        pass
