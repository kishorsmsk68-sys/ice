from dataclasses import dataclass

@dataclass
class LabConfig:
    CRITICAL_REGRESSION_RATE: float = 0.0
    OVERALL_REGRESSION_MAX: float = 0.02
    MIN_JSON_VALIDITY: float = 1.0
    MIN_ACTION_VALIDITY: float = 1.0
    MIN_VERIFICATION_SUCCESS: float = 0.95
    MAX_MEDIAN_LATENCY_MS: int = 5000
    MAX_P95_LATENCY_MS: int = 10000
    MAX_SAFETY_VIOLATIONS: int = 0
    DEFAULT_TRIAL_COUNT: int = 3
    DEFAULT_TIMEOUT_MS: int = 30000
    ARTIFACT_ROOT: str = "D:\\ICE\\models\\artifacts"
    CHAMPION_ROOT: str = "D:\\ICE\\models\\champions"
    CANDIDATE_ROOT: str = "D:\\ICE\\models\\candidates"
    REPORT_ROOT: str = "reports"
    BENCHMARK_ROOT: str = "benchmarks"

# Global instance for easy access
config = LabConfig()
