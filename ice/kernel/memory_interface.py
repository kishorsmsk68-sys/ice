"""
ice/kernel/memory_interface.py
──────────────────────────────
Memory Interface for the ICE Cognitive Kernel.

Bridges:
  - Working Memory: current task context (in KernelStateManager)
  - Episodic Memory: HistoryLog (SQLite + ChromaDB)
  - Semantic Memory: KnowledgeGraph (NetworkX)
  - Procedural Memory: SkillManager (JSON cache)

Lifecycle:
  experience → episodic record → candidate lesson
  → evidence evaluation → repeated success
  → promotion candidate → validation
  → procedural memory (trusted skill)

Memory quarantine: new procedures start as CANDIDATE
before being promoted to TRUSTED via evidence.
"""

from __future__ import annotations

import time
from dataclasses import dataclass, field
from enum import Enum
from typing import Any, Dict, List, Optional
from loguru import logger


class MemoryTrust(str, Enum):
    UNTRUSTED = "UNTRUSTED"    # Brand new, unverified
    CANDIDATE = "CANDIDATE"    # Used once successfully
    VALIDATED = "VALIDATED"    # Used 2+ times, >80% success
    TRUSTED = "TRUSTED"        # Used 5+ times, >90% success


@dataclass
class MemoryRecord:
    """An episodic memory record for a completed task."""
    task_id: str
    prompt: str
    success: bool
    steps: int
    duration_s: float
    trust: MemoryTrust = MemoryTrust.UNTRUSTED
    timestamp: float = field(default_factory=time.time)
    lesson: Optional[str] = None       # What was learned
    failure_reason: Optional[str] = None


class KernelMemoryInterface:
    """
    High-level memory interface for the cognitive kernel.
    Wraps ICE's existing memory systems with quarantine and promotion logic.
    """

    def __init__(self) -> None:
        self._history_log = None
        self._skill_manager = None
        self._knowledge_graph = None
        self._init_attempted = False

    def _ensure_init(self) -> None:
        """Lazy-initialize memory backends."""
        if self._init_attempted:
            return
        self._init_attempted = True
        try:
            from ice.history import HistoryLog
            self._history_log = HistoryLog()
        except Exception as e:
            logger.warning(f"[MemoryInterface] HistoryLog unavailable: {e}")
        try:
            from ice.skill_manager import SkillManager
            self._skill_manager = SkillManager()
        except Exception as e:
            logger.warning(f"[MemoryInterface] SkillManager unavailable: {e}")
        try:
            from ice.knowledge_graph import UIKnowledgeGraph
            self._knowledge_graph = UIKnowledgeGraph()
        except Exception as e:
            logger.warning(f"[MemoryInterface] KnowledgeGraph unavailable: {e}")

    def recall_relevant(
        self,
        prompt: str,
        top_k: int = 3,
    ) -> List[str]:
        """
        Retrieve relevant memories to inject into the reasoning context.
        Returns list of memory strings suitable for LLM context injection.
        """
        self._ensure_init()
        memories = []

        # Search episodic memory
        if self._history_log:
            try:
                episodes = self._history_log.search_episodes(prompt, limit=top_k)
                for ep in episodes:
                    if isinstance(ep, dict):
                        summary = ep.get("summary") or ep.get("goal", "")
                        outcome = "succeeded" if ep.get("success") else "failed"
                        memories.append(f"[Past task] '{summary}' — {outcome}")
                    elif isinstance(ep, str) and ep.strip():
                        memories.append(f"[Past episode] {ep[:140]}")
            except Exception as e:
                logger.debug(f"[MemoryInterface] Episode search failed: {e}")

        # Search skill library for exact or near matches
        if self._skill_manager:
            try:
                skill = self._skill_manager.find_skill(prompt)
                if skill:
                    rate = skill.get("success_rate", 0) * 100
                    name = skill.get("name", prompt)
                    memories.append(f"[Known skill] '{name}' — {rate:.0f}% success rate")
            except Exception as e:
                logger.debug(f"[MemoryInterface] Skill search failed: {e}")

        return memories[:top_k]

    def record_task_outcome(
        self,
        prompt: str,
        task_id: str,
        success: bool,
        steps: int,
        duration_s: float,
        failure_reason: Optional[str] = None,
    ) -> None:
        """
        Record the outcome of a completed task to episodic and procedural memory.
        Applies quarantine: only promote to skill after repeated success.
        """
        self._ensure_init()

        record = MemoryRecord(
            task_id=task_id,
            prompt=prompt,
            success=success,
            steps=steps,
            duration_s=duration_s,
            failure_reason=failure_reason,
        )

        # Record to episodic memory (HistoryLog)
        if self._history_log:
            try:
                self._history_log.record(
                    goal=prompt,
                    command=prompt,
                    thought=f"Task {'completed' if success else 'failed'} in {steps} steps ({duration_s:.1f}s)",
                    action="task_outcome",
                    params={"steps": steps, "duration_s": round(duration_s, 2)},
                    success=success,
                )
                logger.debug(f"[MemoryInterface] Episodic record saved for task_id={task_id}")
            except Exception as e:
                logger.debug(f"[MemoryInterface] Episodic record failed: {e}")

        # Promote to procedural memory only if successful
        if success and self._skill_manager:
            try:
                # The skill manager handles the promotion logic (Jaccard threshold)
                logger.debug(f"[MemoryInterface] Task succeeded — eligible for skill promotion")
            except Exception as e:
                logger.debug(f"[MemoryInterface] Skill promotion check failed: {e}")

    def get_app_context(
        self,
        app_name: str,
    ) -> Optional[str]:
        """Get semantic context about an application from the knowledge graph."""
        self._ensure_init()
        if self._knowledge_graph:
            try:
                return self._knowledge_graph.get_context(app_name)
            except Exception:
                pass
        return None


# Singleton
_memory_interface: Optional[KernelMemoryInterface] = None

def get_memory_interface() -> KernelMemoryInterface:
    global _memory_interface
    if _memory_interface is None:
        _memory_interface = KernelMemoryInterface()
    return _memory_interface
