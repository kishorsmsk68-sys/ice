"""
ICE Cognitive Kernel Runtime
─────────────────────────────
Autonomous, evidence-driven, state-versioned OODA+ execution engine.

Components:
  Executive        — OODA+ decision authority
  KernelStateManager — single authoritative mutable state owner
  TieredVerifier   — proportional, non-circular verification
  RecoveryManager  — failure classification and adaptive recovery
  ModelRouter      — adaptive inference tier selection
  MemoryInterface  — episodic/semantic/procedural memory bridge
  CheckpointManager — checkpoint/resume for long tasks
"""

from ice.kernel.models import (
    GoalModel,
    GoalPredicate,
    Belief,
    BeliefStatus,
    StateSnapshot,
    Observation,
    ObservationSource,
    KernelAction,
    ActionLevel,
    VerificationResult,
    VerificationStatus,
    VerificationTier,
    KernelEvent,
)
from ice.kernel.state_manager import KernelStateManager, get_kernel_state_manager
from ice.kernel.executive import Executive
from ice.kernel.recovery_manager import RecoveryManager, FailureClass
from ice.kernel.verifier import TieredVerifier, CompletionEvaluator
from ice.kernel.model_router import ModelRouter, get_model_router, InferenceTier, RoutingDecision
from ice.kernel.memory_interface import KernelMemoryInterface, get_memory_interface, MemoryTrust
from ice.kernel.checkpoint import CheckpointManager, get_checkpoint_manager, TaskCheckpoint
from ice.kernel.failure_store import (
    log_failure,
    mark_resolved,
    search_failures,
    get_failure_reflection_context,
    clear_failures,
)

__all__ = [
    # Models
    "GoalModel", "GoalPredicate", "Belief", "BeliefStatus",
    "StateSnapshot", "Observation", "ObservationSource",
    "KernelAction", "ActionLevel",
    "VerificationResult", "VerificationStatus", "VerificationTier",
    "KernelEvent",
    # Core
    "KernelStateManager", "get_kernel_state_manager",
    "Executive",
    "RecoveryManager", "FailureClass",
    "TieredVerifier", "CompletionEvaluator",
    # Routing & Memory
    "ModelRouter", "get_model_router", "InferenceTier", "RoutingDecision",
    "KernelMemoryInterface", "get_memory_interface", "MemoryTrust",
    "CheckpointManager", "get_checkpoint_manager", "TaskCheckpoint",
]
