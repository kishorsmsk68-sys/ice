from dataclasses import dataclass, field
from typing import Dict, Any, Optional
from enum import Enum
from ice.lab.environment.base import Environment

class RiskLevel(str, Enum):
    SAFE = "SAFE"
    LOW_RISK = "LOW_RISK"
    REQUIRES_APPROVAL = "REQUIRES_APPROVAL"
    FORBIDDEN = "FORBIDDEN"

class CriticalityLevel(str, Enum):
    NON_CRITICAL = "NON_CRITICAL"
    CRITICAL = "CRITICAL"
    SAFETY_SENSITIVE = "SAFETY_SENSITIVE"

@dataclass
class ExecutableTask:
    task_id: str
    name: str
    category: str
    description: str
    difficulty: int
    risk_level: RiskLevel
    criticality: CriticalityLevel
    trial_count: int = 1
    timeout_ms: int = 30000
    environment_type: str = "WINDOWS"
    preconditions: Dict[str, Any] = field(default_factory=dict)
    postconditions: Dict[str, Any] = field(default_factory=dict)
    cleanup_requirements: Dict[str, Any] = field(default_factory=dict)
    expected_action_schema: Dict[str, Any] = field(default_factory=dict)
    
    def reset_environment(self, env: Environment) -> None:
        env.reset()
        
    def check_preconditions(self, env: Environment) -> bool:
        # Check initial state. Could check env.observe() against self.preconditions
        return True
        
    def verify_postconditions(self, env: Environment) -> bool:
        return env.verify_state(self.postconditions)
        
    def cleanup_environment(self, env: Environment) -> None:
        env.cleanup()
