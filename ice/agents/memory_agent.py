"""
ice/agents/memory_agent.py
──────────────────────────
Specialist Memory Agent.

Responsibilities:
  - After each successful step, records to the appropriate memory tier
  - Before planning, queries past episodes and skills for relevant context
  - Manages the Skill Library (Phase 10)
  - Updates the Knowledge Graph (Phase 11)
  - Provides context to the Reasoning Agent via WorldState

Memory Tiers:
  - Working Memory  (in WorldState — current task steps)
  - Episodic Memory (ChromaDB — past full task records)
  - Semantic Memory (ChromaDB — facts about apps/shortcuts)
  - Procedural      (JSON skills/ — reusable step sequences)
"""

from __future__ import annotations

from loguru import logger
from PIL import Image

from ice.agents.reasoning_agent import ActionDecision
from ice.agents.verifier_agent import VerificationResult
from ice.world_model import WorldState


class MemoryAgent:
    """
    Manages all memory tiers. Called by the Orchestrator after each step.
    """

    def __init__(self) -> None:
        # Lazily imported to avoid circular deps
        self._history = None
        self._skill_manager = None
        self._knowledge_graph = None

    def _get_history(self):
        if self._history is None:
            from ice.history import HistoryLog
            self._history = HistoryLog()
        return self._history

    def _get_skill_manager(self):
        if self._skill_manager is None:
            try:
                from ice.skill_manager import SkillManager
                self._skill_manager = SkillManager()
            except ImportError:
                pass
        return self._skill_manager

    def _get_kg(self):
        if self._knowledge_graph is None:
            try:
                from ice.knowledge_graph import UIKnowledgeGraph
                self._knowledge_graph = UIKnowledgeGraph()
            except ImportError:
                pass
        return self._knowledge_graph

    def record_step(
        self,
        world_state: WorldState,
        decision: ActionDecision,
        verification: VerificationResult,
        screenshot: Image.Image | None = None,
    ) -> None:
        """
        Record a completed step into all relevant memory tiers.
        Called after every step, success or failure.
        """
        success = verification.success and verification.critic_approved

        # Working Memory — already in world_state.completed_steps / failed_steps

        # Episodic / Long-term Memory (ChromaDB)
        try:
            from ice.capture import save_debug
            saved_path = save_debug(screenshot, f"step_{world_state.total_steps}") if screenshot else None

            history = self._get_history()
            history.record(
                goal=world_state.current_goal,
                command=world_state.current_goal,
                thought=decision.thought,
                action=decision.action,
                params=decision.params,
                success=success,
                screenshot_path=str(saved_path) if saved_path else None,
            )
        except Exception as e:
            logger.debug(f"[MemoryAgent] Episodic record failed (non-fatal): {e}")

        # Knowledge Graph — update UI relationships from current elements
        try:
            kg = self._get_kg()
            if kg and world_state.active_app:
                for el in world_state.detected_elements[:10]:  # Top 10 elements
                    if el.label:
                        kg.add_relationship(world_state.active_app, el.label)
        except Exception as e:
            logger.debug(f"[MemoryAgent] KG update failed (non-fatal): {e}")

    def save_task_as_skill(
        self,
        world_state: WorldState,
        success_rate: float = 1.0,
    ) -> None:
        """
        After a full task succeeds, package the steps as a reusable skill.
        Next time the same goal appears, it will be loaded directly.
        """
        sm = self._get_skill_manager()
        if sm is None:
            return
        try:
            steps = [
                {
                    "action": s.action,
                    "params": s.params,
                    "subgoal": s.subgoal,
                }
                for s in world_state.completed_steps
            ]
            if len(steps) == 0:
                logger.debug(f"[MemoryAgent] Task '{world_state.current_goal}' has 0 steps. Skipping skill save.")
                return

            sm.save_skill(
                goal=world_state.current_goal,
                steps=steps,
                success_rate=success_rate,
            )
            logger.info(
                f"[MemoryAgent] ✓ Saved skill for: '{world_state.current_goal}' "
                f"({len(steps)} steps)"
            )
        except Exception as e:
            logger.debug(f"[MemoryAgent] Skill save failed (non-fatal): {e}")

    def find_skill(self, goal: str) -> dict | None:
        """Check if a reusable skill exists for this goal."""
        sm = self._get_skill_manager()
        if sm is None:
            return None
        try:
            return sm.find_skill(goal)
        except Exception:
            return None

    def recall(self, query: str, limit: int = 3) -> list[str]:
        """
        Retrieve relevant past Reflexion lessons, reusable skills, and recent
        episodic memories for a command. Never raises or blocks on missing DBs.
        """
        memories: list[str] = []

        # 1. Reflexion failure store
        try:
            from ice.kernel.failure_store import get_failure_reflection_context
            ref_ctx = get_failure_reflection_context(query, limit=limit)
            if ref_ctx:
                memories.append(ref_ctx)
        except Exception as exc:
            logger.debug(f"[MemoryAgent] failure_store recall note: {exc}")

        # 2. Reflexion SQLite advisory lesson
        try:
            from ice.kernel.reflection import get_relevant_lesson
            lesson = get_relevant_lesson(query)
            if lesson:
                memories.append(f"[Lesson] {lesson}")
        except Exception as exc:
            logger.debug(f"[MemoryAgent] reflection recall note: {exc}")

        # 3. Procedural skill match
        skill = self.find_skill(query)
        if skill:
            rate = float(skill.get("success_rate", 1.0)) * 100
            memories.append(f"[Skill] '{skill.get('name', query)}' ({rate:.0f}% success)")

        return memories[:limit]
