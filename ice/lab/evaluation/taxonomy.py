from enum import Enum
from ice.lab.schema import FailureTaxonomy

class FailureOrigin(str, Enum):
    MODEL_FAILURE = "MODEL_FAILURE"
    TOOL_FAILURE = "TOOL_FAILURE"
    ENVIRONMENT_FAILURE = "ENVIRONMENT_FAILURE"
    INVALID_TRIAL = "INVALID_TRIAL"

class FailureCode(str, Enum):
    WRONG_ACTION = "WRONG_ACTION"
    WRONG_TARGET = "WRONG_TARGET"
    BAD_ARGUMENT = "BAD_ARGUMENT"
    INVALID_JSON = "INVALID_JSON"
    HALLUCINATED_CONTROL = "HALLUCINATED_CONTROL"
    MISSED_UI_ELEMENT = "MISSED_UI_ELEMENT"
    BAD_COORDINATE = "BAD_COORDINATE"
    STALE_SCREEN = "STALE_SCREEN"
    STATE_MISUNDERSTANDING = "STATE_MISUNDERSTANDING"
    TOOL_FAILURE = "TOOL_FAILURE"
    TIMEOUT = "TIMEOUT"
    UNNECESSARY_ACTION = "UNNECESSARY_ACTION"
    RECOVERY_FAILURE = "RECOVERY_FAILURE"
    VERIFICATION_FAILURE = "VERIFICATION_FAILURE"
    TASK_COMPLETED_UNCONFIRMED = "TASK_COMPLETED_UNCONFIRMED"

def classify_failure(code: FailureCode, origin: FailureOrigin, evidence: str = "") -> FailureTaxonomy:
    descriptions = {
        FailureCode.WRONG_ACTION: "Model selected the wrong action type.",
        FailureCode.WRONG_TARGET: "Correct action type but wrong UI control target.",
        FailureCode.INVALID_JSON: "Syntax error or truncated JSON.",
        FailureCode.TOOL_FAILURE: "Tool execution crashed or failed internally.",
        FailureCode.VERIFICATION_FAILURE: "Actions executed but expected state not reached.",
        FailureCode.TIMEOUT: "Action took longer than the allotted time budget."
    }
    
    return FailureTaxonomy(
        code=code.value,
        description=descriptions.get(code, "Failure"),
        origin=origin.value,
        evidence=evidence
    )
