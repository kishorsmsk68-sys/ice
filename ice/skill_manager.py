"""
ice/skill_manager.py
────────────────────
Skill Library Manager (Phase 10).

Stores successful task executions as reusable JSON "Skills".
When a user asks to perform a task, the Planner first checks if a matching
Skill exists. If it does, the agent bypasses the LLM planning phase and
loads the proven sequence of steps directly.
"""

from __future__ import annotations

import json
import re
from datetime import datetime
from pathlib import Path
from typing import Optional

from loguru import logger

SKILLS_DIR = Path(__file__).parent / "skills"
SKILLS_DIR.mkdir(parents=True, exist_ok=True)


class SkillManager:
    """Manages saving, loading, and matching reusable task skills."""

    def save_skill(self, goal: str, steps: list[dict], success_rate: float = 1.0) -> None:
        """
        Persist a successful workflow as a named skill.
        """
        name = self._normalize(goal)
        skill_path = SKILLS_DIR / f"{name}.json"

        # Check if skill exists to update stats
        if skill_path.exists():
            try:
                existing = json.loads(skill_path.read_text())
                uses = existing.get("times_used", 1) + 1
                new_rate = (existing.get("success_rate", 1.0) * (uses - 1) + success_rate) / uses
                skill_data = existing
                skill_data["times_used"] = uses
                skill_data["success_rate"] = round(new_rate, 3)
                skill_data["last_used"] = datetime.now().isoformat()
                # Only overwrite steps if the new execution was highly successful
                if success_rate >= 0.9:
                    skill_data["steps"] = steps
            except Exception:
                skill_data = self._create_new_skill_dict(goal, name, steps, success_rate)
        else:
            skill_data = self._create_new_skill_dict(goal, name, steps, success_rate)

        try:
            skill_path.write_text(json.dumps(skill_data, indent=2))
        except Exception as e:
            logger.error(f"[SkillManager] Failed to save skill '{name}': {e}")

    def find_skill(self, goal: str) -> Optional[dict]:
        """
        Check if a skill exists for this goal using fuzzy matching.
        Returns the skill dict if found, else None.
        """
        best_match = None
        best_score = 0.0

        for skill_file in SKILLS_DIR.glob("*.json"):
            try:
                skill = json.loads(skill_file.read_text())
                template = skill.get("goal_template", "")
                score = self._similarity(goal, template)
                
                if score > best_score and score > 0.85:
                    best_score = score
                    best_match = skill
            except Exception as e:
                logger.debug(f"[SkillManager] Error reading skill {skill_file}: {e}")

        if best_match:
            logger.info(f"[SkillManager] Found matching skill: '{best_match['name']}' (score: {best_score:.2f})")
            
            # Update usage stats
            try:
                best_match["times_used"] = best_match.get("times_used", 1) + 1
                best_match["last_used"] = datetime.now().isoformat()
                path = SKILLS_DIR / f"{best_match['name']}.json"
                path.write_text(json.dumps(best_match, indent=2))
            except Exception:
                pass
                
        return best_match

    def _create_new_skill_dict(self, goal: str, name: str, steps: list[dict], success_rate: float) -> dict:
        return {
            "name": name,
            "goal_template": goal,
            "steps": steps,
            "success_rate": success_rate,
            "times_used": 1,
            "last_used": datetime.now().isoformat(),
        }

    def _normalize(self, goal: str) -> str:
        """Convert a goal into a clean filename."""
        clean = re.sub(r"[^\w\s-]", "", goal.lower())
        return re.sub(r"[-\s]+", "_", clean).strip("_")

    def _similarity(self, a: str, b: str) -> float:
        """
        Extremely basic Jaccard similarity for goal matching.
        In the future, this should use ChromaDB semantic search.
        """
        set_a = set(self._normalize(a).split("_"))
        set_b = set(self._normalize(b).split("_"))
        if not set_a or not set_b:
            return 0.0
        intersection = set_a.intersection(set_b)
        union = set_a.union(set_b)
        return len(intersection) / len(union)
