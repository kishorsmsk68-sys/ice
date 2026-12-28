"""
ice/agents/teamwork.py
──────────────────────
Internal Agent Teamwork & Pre-Flight Shared Understanding Coordinator.

Coordinates MemoryAgent (past Reflexion lessons + skills + episodes),
VisionAgent / WindowContext (current foreground OS state), and
CognitiveCouncil / ReasoningAgent (intent disambiguation + risk + plan)
via the shared WorldState blackboard, emitting structured team trace logs:
    [Teamwork: <Agent> -> <Decision>]
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Callable, Optional

from loguru import logger


def emit_team_trace(
    agent_name: str,
    decision: str,
    ui_emit_cb: Optional[Callable[[str, Any], None]] = None,
    world_state: Any = None,
) -> str:
    """Emit a structured `[Teamwork: <Agent> -> <Decision>]` trace."""
    line = f"[Teamwork: {agent_name} -> {decision}]"
    logger.info(line)

    if world_state is not None:
        trace = getattr(world_state, "team_trace", None)
        if isinstance(trace, list):
            trace.append(line)
            if len(trace) > 30:
                del trace[:-30]

    if ui_emit_cb is not None:
        try:
            ui_emit_cb("thought", line)
        except Exception:
            pass
    return line


@dataclass
class PreFlightReport:
    """Shared understanding synthesized by internal agents before execution."""
    command: str
    active_app: str = "unknown"
    window_title: str = "unknown"
    memory_lessons: list[str] = field(default_factory=list)
    risk_level: str = "low"
    requires_confirmation: bool = False
    council_summary: str = ""
    suggested_action: Optional[dict[str, Any]] = None
    traces: list[str] = field(default_factory=list)

    def to_prompt_context(self) -> str:
        """Compact summary for LLM / ReasoningAgent consumption."""
        parts = []
        if self.memory_lessons:
            parts.append("Memory Lessons:\n  - " + "\n  - ".join(self.memory_lessons[:3]))
        if self.council_summary:
            parts.append(f"Council: {self.council_summary}")
        return "\n".join(parts)


class TeamworkCoordinator:
    """
    Lightweight pre-flight coordinator.
    - For trivial fast actions, runs in <2ms without blocking.
    - For high-impact or multi-step tasks, coordinates MemoryAgent, VisionAgent,
      and CognitiveCouncil via WorldState and logs structured teamwork traces.
    """

    @staticmethod
    def is_trivial_fast_action(command: str) -> bool:
        low = command.lower().strip()
        words = low.split()
        if len(words) <= 3 and any(
            low.startswith(p) for p in ("open ", "launch ", "volume ", "mute", "unmute", "scroll ")
        ):
            return True
        return False

    def pre_flight(
        self,
        command: str,
        world_state: Any,
        memory_agent: Any = None,
        vision_agent: Any = None,
        ui_emit_cb: Optional[Callable[[str, Any], None]] = None,
    ) -> PreFlightReport:
        """Run pre-flight shared understanding across internal agents."""
        report = PreFlightReport(command=command)

        # 1. VisionAgent / WindowContext (fast <2ms OS state)
        if vision_agent is not None and hasattr(vision_agent, "quick_context"):
            try:
                win_info = vision_agent.quick_context(world_state)
                report.active_app = win_info.get("app_name", getattr(world_state, "active_app", "unknown"))
                report.window_title = win_info.get("title", getattr(world_state, "active_window_title", "unknown"))
            except Exception:
                pass
        else:
            report.active_app = getattr(world_state, "active_app", "unknown")
            report.window_title = getattr(world_state, "active_window_title", "unknown")

        if self.is_trivial_fast_action(command):
            t = emit_team_trace(
                "Router",
                f"Fast-path trivial action '{command[:40]}' (app={report.active_app})",
                ui_emit_cb=ui_emit_cb,
                world_state=world_state,
            )
            report.traces.append(t)
            return report

        report.traces.append(
            emit_team_trace(
                "VisionAgent",
                f"Active OS context: {report.active_app} ({report.window_title[:40]})",
                ui_emit_cb=ui_emit_cb,
                world_state=world_state,
            )
        )

        # 2. MemoryAgent (Reflexion lessons + skills + episodes)
        if memory_agent is not None and hasattr(memory_agent, "recall"):
            try:
                lessons = memory_agent.recall(command, limit=3) or []
                report.memory_lessons = lessons
                if lessons:
                    report.traces.append(
                        emit_team_trace(
                            "MemoryAgent",
                            f"Injected {len(lessons)} relevant lesson(s)/skill(s)",
                            ui_emit_cb=ui_emit_cb,
                            world_state=world_state,
                        )
                    )
            except Exception as exc:
                logger.debug(f"[Teamwork] MemoryAgent recall note: {exc}")

        # 3. CognitiveCouncil (4-role pre-flight deliberation)
        try:
            from ice.kernel.council import get_council

            scene_sum = (
                world_state.scene_graph.to_llm_summary()
                if getattr(world_state, "scene_graph", None)
                else ""
            )
            verdict = get_council().deliberate(
                task_text=command,
                active_app=report.active_app,
                window_title=report.window_title,
                scene_summary=scene_sum,
                memory_lessons="\n".join(report.memory_lessons),
            )
            report.risk_level = verdict.risk_level
            report.requires_confirmation = verdict.requires_confirmation
            report.council_summary = verdict.summary
            report.suggested_action = verdict.suggested_action
            report.traces.append(
                emit_team_trace(
                    "CognitiveCouncil",
                    f"Risk={verdict.risk_level.upper()} conf={verdict.confidence:.0%} | {verdict.alternative[:60]}",
                    ui_emit_cb=ui_emit_cb,
                    world_state=world_state,
                )
            )
        except Exception as exc:
            logger.debug(f"[Teamwork] Council note: {exc}")

        return report
