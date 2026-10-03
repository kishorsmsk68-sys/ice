"""
ice/state_machine.py
────────────────────
Agent state machine — defines the five operating modes and legal transitions.

States:
    IDLE        → waiting for a user command
    PLANNING    → LLM is deciding the next action
    EXECUTING   → an OS action is being performed
    VERIFYING   → closed-loop: MSE/SSIM checking if action changed the screen
    CONFIRMING  → waiting for user yes/no on a risky action
    ERROR       → an unrecoverable error occurred; agent pauses

Legal transitions (enforced at runtime):
    IDLE        → PLANNING
    PLANNING    → EXECUTING | CONFIRMING | IDLE (done/error)
    EXECUTING   → VERIFYING | PLANNING | IDLE (done) | ERROR
    VERIFYING   → PLANNING (re-plan) | IDLE (done) | ERROR
    CONFIRMING  → EXECUTING | IDLE (cancelled)
    ERROR       → IDLE (reset)
"""

from __future__ import annotations

from enum import Enum, auto
from loguru import logger


class State(Enum):
    IDLE       = auto()
    PLANNING   = auto()
    EXECUTING  = auto()
    VERIFYING  = auto()   # Closed-loop: MSE/SSIM check after each action
    CONFIRMING = auto()
    ERROR      = auto()


# Allowed (from_state, to_state) transitions
_TRANSITIONS: set[tuple[State, State]] = {
    (State.IDLE,       State.PLANNING),
    (State.PLANNING,   State.EXECUTING),
    (State.PLANNING,   State.CONFIRMING),
    (State.PLANNING,   State.IDLE),       # task done or model said 'done'
    (State.PLANNING,   State.ERROR),
    (State.EXECUTING,  State.VERIFYING),  # moved to VERIFYING after action
    (State.EXECUTING,  State.PLANNING),   # next step (skip verify for non-visual)
    (State.EXECUTING,  State.IDLE),       # task complete
    (State.EXECUTING,  State.ERROR),
    (State.VERIFYING,  State.PLANNING),   # verify failed → re-plan
    (State.VERIFYING,  State.IDLE),       # verify passed → task complete
    (State.VERIFYING,  State.ERROR),      # verify exception
    (State.CONFIRMING, State.EXECUTING),  # user approved
    (State.CONFIRMING, State.IDLE),       # user cancelled
    (State.ERROR,      State.IDLE),       # reset
}


class StateMachine:
    """Lightweight state machine that guards invalid transitions."""

    def __init__(self) -> None:
        self._state = State.IDLE

    @property
    def state(self) -> State:
        return self._state

    def transition(self, to: State) -> None:
        """
        Move to a new state.

        Raises:
            RuntimeError: if the transition is not in the allowed set.
        """
        if self._state == to:
            return  # Ignore duplicate transitions safely

        pair = (self._state, to)
        if pair not in _TRANSITIONS:
            raise RuntimeError(
                f"Illegal state transition: {self._state.name} → {to.name}"
            )
        logger.debug(f"[StateMachine] {self._state.name} → {to.name}")
        self._state = to

    def is_idle(self) -> bool:
        return self._state == State.IDLE

    def reset(self) -> None:
        """Force-reset to IDLE regardless of current state (emergency use only)."""
        logger.warning(f"[StateMachine] Force-reset from {self._state.name} → IDLE")
        self._state = State.IDLE
