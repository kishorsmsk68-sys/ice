"""
ice/task_runner.py
──────────────────
Dual-queue task orchestration for Ice AI.

Design:
  ┌─────────────────────────────────────────────────────────────────────────┐
  │  Main Sequence Queue  (FIFO — collections.deque)                        │
  │  ─────────────────────────────────────────────────────────────────────  │
  │  Holds the ordered list of sub-goals for the current high-level task.   │
  │  e.g. ["open Chrome", "navigate to gmail.com", "click Compose"]         │
  │                                                                          │
  │  Interrupt Stack      (LIFO — list used as stack)                        │
  │  ─────────────────────────────────────────────────────────────────────  │
  │  Holds injected sub-goals that must be resolved BEFORE the main queue   │
  │  resumes. e.g. "unlock screen" blocks everything until it's done.       │
  └─────────────────────────────────────────────────────────────────────────┘

Usage:
    runner = TaskRunner()
    runner.load(["open Chrome", "go to gmail.com", "click Compose"])

    while not runner.empty():
        goal = runner.next()
        # ... execute goal ...
        # If something unexpected happens:
        runner.interrupt("unlock screen")
        runner.interrupt("enter PIN")   # this runs first (LIFO)
"""

from __future__ import annotations

from collections import deque
from dataclasses import dataclass, field
from typing import Optional, Any, Union

from loguru import logger


@dataclass
class Task:
    """
    Structured unit of work for the TaskRunner.

    Attributes:
        command:     The natural-language sub-goal or action string.
        priority:    Lower = higher priority. 0 is highest, 10 is lowest.
        max_retries: How many times the agent may retry before giving up.
        context:     Optional key/value metadata (e.g. source app, step index).
        retries:     (internal) Retry counter.
    """
    command: str
    priority: int = 5
    max_retries: int = 1  # Phase 10: Try once, then RecoveryWaterfall handles all retries.
    context: dict[str, Any] = field(default_factory=dict)
    retries: int = field(default=0, compare=False, repr=False)

    def __str__(self) -> str:
        return self.command

    def can_retry(self) -> bool:
        return self.retries < self.max_retries

    def increment_retry(self) -> "Task":
        """Return a copy with retry count incremented."""
        return Task(
            command=self.command,
            priority=self.priority,
            max_retries=self.max_retries,
            context=self.context,
            retries=self.retries + 1,
        )


class TaskRunner:
    """Manages the FIFO main queue and LIFO interrupt stack."""

    def __init__(self) -> None:
        self._queue: deque[Task] = deque()       # FIFO — main sequence
        self._stack: list[Task] = []             # LIFO — interrupts

    def _ensure_task(self, goal: Union[str, "Task"], **kwargs) -> "Task":
        """Normalize a str or Task into a Task."""
        if isinstance(goal, Task):
            return goal
        return Task(command=str(goal), **kwargs)

    # ── Loading ───────────────────────────────────────────────────────────────

    def load(self, goals: list[Union[str, Task]]) -> None:
        """
        Replace the main sequence queue with a new ordered list of sub-goals.
        Clears any existing queue and interrupt stack.

        Args:
            goals: Ordered list of sub-goal strings or Task objects.
        """
        self._queue = deque([self._ensure_task(g) for g in goals])
        self._stack.clear()
        logger.info(f"[TaskRunner] Loaded {len(goals)} goals.")

    def enqueue(self, goal: Union[str, Task]) -> None:
        """Append a single sub-goal to the END of the main sequence queue."""
        task = self._ensure_task(goal)
        self._queue.append(task)
        logger.debug(f"[TaskRunner] Enqueued: '{task.command}' (priority={task.priority})")

    def interrupt(self, goal: Union[str, Task]) -> None:
        """
        Push a sub-goal onto the interrupt stack.
        It will be returned by next() BEFORE anything in the main queue.

        Args:
            goal: The urgent sub-goal to inject (e.g., "unlock screen").
        """
        task = self._ensure_task(goal)
        self._stack.append(task)
        logger.info(f"[TaskRunner] Interrupt pushed: '{task.command}'")

    # ── Consuming ─────────────────────────────────────────────────────────────

    def next(self) -> Optional[Task]:
        """
        Return the next sub-goal to execute.

        Priority:
          1. Interrupt stack (LIFO) — pops from top.
          2. Main sequence queue (FIFO) — pops from front.

        Returns:
            Next Task object, or None if both are empty.
        """
        if self._stack:
            task = self._stack.pop()
            logger.info(f"[TaskRunner] Next (interrupt): '{task.command}'")
            return task

        if self._queue:
            task = self._queue.popleft()
            logger.info(f"[TaskRunner] Next (queue): '{task.command}' (retries={task.retries}/{task.max_retries})")
            return task

        return None

    def empty(self) -> bool:
        """True when there are no more goals in either the queue or stack."""
        return not self._queue and not self._stack

    def clear(self) -> None:
        """Discard all pending goals (e.g., on user abort)."""
        self._queue.clear()
        self._stack.clear()
        logger.warning("[TaskRunner] All tasks cleared.")

    def retry(self, task: Task) -> bool:
        """Re-push a task for retry if it has retries remaining.

        Returns:
            True if re-queued, False if all retries exhausted.
        """
        if task.can_retry():
            retried = task.increment_retry()
            self._stack.append(retried)
            logger.warning(
                f"[TaskRunner] Retrying '{task.command}' "
                f"(attempt {retried.retries}/{task.max_retries})"
            )
            return True
        logger.error(f"[TaskRunner] '{task.command}' exhausted all {task.max_retries} retries.")
        return False

    # ── Inspection ────────────────────────────────────────────────────────────

    @property
    def pending_count(self) -> int:
        return len(self._queue) + len(self._stack)

    def snapshot(self) -> list[str]:
        """Return pending commands as strings for debugging/logging."""
        stack_cmds = [t.command for t in reversed(self._stack)]
        queue_cmds = [t.command for t in self._queue]
        return stack_cmds + queue_cmds

    def __repr__(self) -> str:
        return (
            f"TaskRunner(queue={[t.command for t in self._queue]}, "
            f"stack={[t.command for t in self._stack]})"
        )
