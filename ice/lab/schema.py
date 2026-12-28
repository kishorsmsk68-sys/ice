from dataclasses import dataclass, field
from typing import List, Dict, Any, Optional
from enum import Enum

class CandidateType(str, Enum):
    MODEL = "MODEL"
    PROMPT = "PROMPT"
    SCHEMA = "SCHEMA"
    CONFIGURATION = "CONFIGURATION"
    MOCK = "MOCK"

@dataclass
class CandidateManifest:
    candidate_id: str
    candidate_type: CandidateType
    parent_champion_id: str
    created_at: str
    description: str
    configuration: Dict[str, Any] = field(default_factory=dict)
    runtime_requirements: Dict[str, Any] = field(default_factory=dict)
    checksum: Optional[str] = None
    lineage_metadata: Dict[str, Any] = field(default_factory=dict)

@dataclass
class ObservationSnapshot:
    step: int
    active_window: str
    process: str
    focused_control: Optional[str] = None
    ui_tree_summary: Optional[str] = None
    timestamp: str = ""
    observation_id: str = ""
    extra: Dict[str, Any] = field(default_factory=dict)

@dataclass
class Action:
    step: int
    action_type: str
    parameters: Dict[str, Any] = field(default_factory=dict)
    approval_token: Optional[str] = None

@dataclass
class ActionResult:
    status: str = "SUCCESS"
    message: str = ""
    extra: Dict[str, Any] = field(default_factory=dict)
    success: bool = True
    output: Any = None
    error: Optional[str] = None

    def __post_init__(self):
        if not self.success and self.status == "SUCCESS":
            self.status = "FAILURE"
        if self.error and not self.message:
            self.message = str(self.error)

@dataclass
class FailureTaxonomy:
    code: str
    description: str
    origin: str  # MODEL_FAILURE, TOOL_FAILURE, ENVIRONMENT_FAILURE, INVALID_TRIAL
    evidence: str = ""
    recommended_diagnostic_signal: str = ""

@dataclass
class TrajectoryMetrics:
    elapsed_ms: int = 0
    time_to_first_action_ms: int = 0
    total_actions: int = 0
    invalid_actions: int = 0
    retries: int = 0
    json_valid: bool = True
    cpu_peak_percent: float = 0.0
    ram_used_mb: float = 0.0
    vram_used_mb: float = 0.0

@dataclass
class TrajectoryTrace:
    experiment_id: str
    trial_id: str
    task_id: str
    candidate_id: str
    model_version: str
    environment_id: str
    
    observations: List[ObservationSnapshot] = field(default_factory=list)
    actions: List[Action] = field(default_factory=list)
    tool_calls: List[ActionResult] = field(default_factory=list)
    
    result: Dict[str, Any] = field(default_factory=lambda: {"success": False, "verified": False})
    failure: Optional[FailureTaxonomy] = None
    metrics: TrajectoryMetrics = field(default_factory=TrajectoryMetrics)
