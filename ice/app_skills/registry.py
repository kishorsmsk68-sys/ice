"""Registry and routing boundary for application-specialist workflows."""

from __future__ import annotations

from typing import Any

from ice.app_skills.catalog import SKILL_CATALOG, detect_skill, get_skill
from ice.app_skills import whatsapp
from ice.app_skills import local_files


def build_specialist_plan(command: str) -> list[dict[str, Any]] | None:
    """Return a specialist plan, or None for generic planning."""
    local_plan = local_files.get_plan(command)
    if local_plan is not None:
        return local_plan
    return whatsapp.get_plan(command)


def specialist_action(step: dict[str, Any]):
    """Return a semantic action for a specialist step."""
    skill = step.get("skill", "")
    
    # Handle system-level skill operations (screenshots, etc.)
    if skill == "system":
        operation = step.get("skill_operation", "")
        params = step.get("skill_params", {})
        if operation == "screenshot":
            from ice.app_skills.whatsapp import SpecialistAction
            return SpecialistAction(
                action="screenshot",
                params=params,
                thought=f"Capture fullscreen screenshot to {params.get('path', 'debug')}.",
            )
        return None

    if skill == "local_files":
        return local_files.action_for_step(step)
    if skill == "whatsapp":
        return whatsapp.action_for_step(step)
    return None


__all__ = ["SKILL_CATALOG", "build_specialist_plan", "detect_skill", "get_skill", "specialist_action"]
