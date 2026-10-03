"""Application-specialist skills for deterministic desktop workflows."""

from ice.app_skills.catalog import SKILL_CATALOG, detect_skill, get_skill
from ice.app_skills.registry import build_specialist_plan, specialist_action

__all__ = ["SKILL_CATALOG", "build_specialist_plan", "detect_skill", "get_skill", "specialist_action"]
