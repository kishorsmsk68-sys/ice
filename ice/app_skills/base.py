"""Shared contract for application-specialist modules."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Protocol


@dataclass(frozen=True)
class SkillSpec:
    key: str
    display_name: str
    control_surface: str
    detection_terms: tuple[str, ...]
    capabilities: tuple[str, ...] = ()
    protected_capabilities: tuple[str, ...] = ()
    evidence_sources: tuple[str, ...] = ()
    research_sources: tuple[str, ...] = ()
    metadata: dict[str, Any] = field(default_factory=dict)


class AppSkill(Protocol):
    """Minimal interface every specialist must satisfy."""

    spec: SkillSpec

    def can_handle(self, command: str, active_app: str = "") -> bool:
        ...

    def build_plan(self, command: str) -> list[dict[str, Any]] | None:
        ...

    def action_for_step(self, step: dict[str, Any]) -> Any | None:
        ...
