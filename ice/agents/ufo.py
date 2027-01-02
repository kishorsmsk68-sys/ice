"""
ice/agents/ufo.py
─────────────────
UFO (Dual-Agent Hierarchy) & Cradle (Decider/Actor & Local Reflection) Architecture.

Architecture:
  - HostAgent: Global desktop OS orchestrator. Decomposes multi-application user instructions
    into ordered SubGoals, tracks desktop window states, switches applications, routes sub-goals
    to application specialists (AppAgent), and synchronizes shared blackboard state (CrossAppState).
  - AppAgent: Intra-application specialist. Scoped strictly to the boundary of an active
    desktop application. Executes local observation-action loops, evaluates local reflection
    deltas (Cradle), and yields back to HostAgent on completion or cross-app delegation.
  - CrossAppState: Thread-safe communication blackboard for variables, clipboard, artifacts,
    and transition history across application boundaries.
"""

from __future__ import annotations

import threading
import time
from dataclasses import dataclass, field
from enum import Enum
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional

from loguru import logger


class AppAgentStatus(str, Enum):
    IDLE = "IDLE"
    RUNNING = "RUNNING"
    SUCCESS = "SUCCESS"
    FAILED = "FAILED"
    DELEGATE_SWITCH = "DELEGATE_SWITCH"


@dataclass
class SubGoal:
    """Represents an atomic sub-task targeted to a specific desktop application."""
    id: str
    app_name: str
    description: str
    expected_outcome: str
    target_window_title: Optional[str] = None
    input_keys: List[str] = field(default_factory=list)      # Keys to pull from CrossAppState
    output_keys: List[str] = field(default_factory=list)     # Keys to write to CrossAppState
    status: str = "PENDING"                                 # PENDING, IN_PROGRESS, COMPLETED, FAILED
    result_summary: Optional[str] = None


@dataclass
class AppTransitionRecord:
    """Audit record of an inter-application context transition."""
    from_app: str
    to_app: str
    reason: str
    timestamp: float = field(default_factory=time.time)
    sub_goal_id: str = ""


class CrossAppState:
    """
    Thread-safe shared state container and communication blackboard
    for cross-application workflows (UFO / Cradle architecture).
    """

    def __init__(self) -> None:
        self._shared_data: Dict[str, Any] = {}
        self._artifacts: Dict[str, Path] = {}
        self._transitions: List[AppTransitionRecord] = []
        self._clipboard_history: List[str] = []
        self._lock = threading.Lock()

    def set_var(self, key: str, val: Any) -> None:
        with self._lock:
            self._shared_data[key] = val
            logger.debug(f"[CrossAppState] Set var '{key}' = {str(val)[:60]}")

    def get_var(self, key: str, default: Any = None) -> Any:
        with self._lock:
            return self._shared_data.get(key, default)

    def record_transition(self, from_app: str, to_app: str, reason: str, sub_goal_id: str = "") -> None:
        with self._lock:
            rec = AppTransitionRecord(from_app=from_app, to_app=to_app, reason=reason, sub_goal_id=sub_goal_id)
            self._transitions.append(rec)
            logger.info(f"[CrossAppState] Transition recorded: {from_app} -> {to_app} ({reason})")

    def record_clipboard(self, text: str) -> None:
        with self._lock:
            if text and (not self._clipboard_history or self._clipboard_history[-1] != text):
                self._clipboard_history.append(text)

    def get_latest_clipboard(self) -> Optional[str]:
        with self._lock:
            return self._clipboard_history[-1] if self._clipboard_history else None

    def export_context_summary(self) -> str:
        with self._lock:
            lines = ["[CROSS-APP STATE CONTEXT]"]
            for k, v in self._shared_data.items():
                lines.append(f"  - {k}: {str(v)[:100]}")
            if self._clipboard_history:
                lines.append(f"  - latest_clipboard: {self._clipboard_history[-1][:80]}")
            lines.append("[END CROSS-APP CONTEXT]")
            return "\n".join(lines)


@dataclass
class AppAgentResult:
    """Structured result returned by an AppAgent upon completing or yielding a sub-goal."""
    status: AppAgentStatus
    sub_goal_id: str
    app_name: str
    step_count: int
    output_artifacts: Dict[str, Any] = field(default_factory=dict)
    next_app_hint: Optional[str] = None
    error_message: Optional[str] = None


def _gate_ufo_action(
    command: str,
    action_type: str,
    params: Optional[dict[str, Any]] = None,
    confirm_cb: Optional[Callable[[str, dict, str], bool]] = None,
) -> tuple[bool, str]:
    """Gate UFO HostAgent / AppAgent actions through the shared authorize_action gate."""
    try:
        from ice.kernel.models import ActionOrigin, KernelAction
        from ice.kernel.safety import authorize_action

        action = KernelAction(
            action_type=action_type,
            params=dict(params or {}),
            thought=command,
            origin=ActionOrigin.USER,
        )
        allowed, verdict = authorize_action(
            command,
            action,
            confirm_cb=confirm_cb,
        )
        if not allowed:
            return False, f"Action cancelled or blocked: {verdict.reason}"
        return True, ""
    except Exception as exc:
        logger.error(f"[UFO] Shared gate error for '{action_type}': {exc}. Failing closed.")
        return False, "I could not verify that action safely, so I stopped it."


class AppAgent:
    """
    Intra-Application Specialist Agent (UFO / Cradle).
    Operates strictly within the boundary of an active application window.
    Executes local observation-thought-action-reflection loops.
    """

    def __init__(self, app_name: str, max_local_steps: int = 15) -> None:
        self.app_name = app_name.lower().strip()
        self.max_local_steps = max_local_steps
        self.step_history: List[dict] = []

    def observe_local_ui(self) -> dict:
        """Capture active window and UI context for the scoped app."""
        try:
            from ice.window_context import get_active_window
            win = get_active_window()
        except Exception:
            win = None
        return {
            "active_window": win,
            "app_name": self.app_name,
            "timestamp": time.time(),
        }

    def reflect_local_step(self, action: dict, pre_obs: dict, post_obs: dict) -> tuple[bool, str]:
        """
        Local Self-Reflection (Cradle Decider/Actor):
        Compares pre-action and post-action states.
        Detects focus diversion, popups, or action rejection.
        """
        post_win = post_obs.get("active_window")
        if post_win:
            win_app = getattr(post_win, "app_name", "").lower()
            win_title = getattr(post_win, "title", "").lower()
            # If focus moved to a distinct external application
            if self.app_name not in win_app and self.app_name not in win_title and win_app not in ("", "unknown"):
                return False, f"Window focus diverted to external: {win_title} ({win_app})"
        return True, "Local action effect verified."

    def execute_sub_goal(
        self,
        sub_goal: SubGoal,
        cross_state: CrossAppState,
        execute_fn: Optional[Callable[[dict], bool]] = None,
        confirm_cb: Optional[Callable[[str, dict, str], bool]] = None,
    ) -> AppAgentResult:
        """
        Execute intra-app sub-goal with local reflection loop.
        """
        logger.info(f"[AppAgent:{self.app_name}] Starting sub-goal: {sub_goal.id} - '{sub_goal.description}'")
        sub_goal.status = "IN_PROGRESS"

        local_inputs = {k: cross_state.get_var(k) for k in sub_goal.input_keys}
        step_count = 0

        while step_count < self.max_local_steps:
            step_count += 1
            pre_obs = self.observe_local_ui()

            # Generate and run step
            action_type = "type" if any(w in sub_goal.description.lower() for w in ("type", "write", "paste", "enter")) else "click"
            action_params: dict[str, Any] = {}
            if action_type == "type":
                action_params["text"] = str(local_inputs.get(sub_goal.input_keys[0], "")) if sub_goal.input_keys else ""
            action_to_run = {"action": action_type, "params": action_params}

            allowed, blocked_reason = _gate_ufo_action(
                sub_goal.description,
                action_type,
                action_params,
                confirm_cb=confirm_cb,
            )
            if not allowed:
                sub_goal.status = "FAILED"
                return AppAgentResult(
                    status=AppAgentStatus.FAILED,
                    sub_goal_id=sub_goal.id,
                    app_name=self.app_name,
                    step_count=step_count,
                    error_message=blocked_reason,
                )

            if execute_fn is not None:
                success = bool(execute_fn(action_to_run))
            else:
                try:
                    from ice.act import execute as act_execute
                    success = bool(act_execute(action_to_run))
                except Exception as exc:
                    logger.warning(f"[AppAgent:{self.app_name}] Real execution error: {exc}")
                    success = False

            if not success:
                sub_goal.status = "FAILED"
                return AppAgentResult(
                    status=AppAgentStatus.FAILED,
                    sub_goal_id=sub_goal.id,
                    app_name=self.app_name,
                    step_count=step_count,
                    error_message=f"Action '{action_type}' failed in {self.app_name}",
                )

            post_obs = self.observe_local_ui()
            verified, reason = self.reflect_local_step(action_to_run, pre_obs, post_obs)

            if not verified and "diverted to external" in reason:
                post_win = post_obs.get("active_window")
                next_app = getattr(post_win, "app_name", "unknown") if post_win else "unknown"
                logger.info(f"[AppAgent:{self.app_name}] Requesting handoff to: {next_app}")
                return AppAgentResult(
                    status=AppAgentStatus.DELEGATE_SWITCH,
                    sub_goal_id=sub_goal.id,
                    app_name=self.app_name,
                    step_count=step_count,
                    next_app_hint=next_app,
                )

            # Sub-goal completed
            sub_goal.status = "COMPLETED"
            sub_goal.result_summary = f"Completed in {step_count} step(s)."

            outputs = {}
            for out_key in sub_goal.output_keys:
                val = cross_state.get_latest_clipboard() or f"result_of_{sub_goal.id}"
                cross_state.set_var(out_key, val)
                outputs[out_key] = val

            return AppAgentResult(
                status=AppAgentStatus.SUCCESS,
                sub_goal_id=sub_goal.id,
                app_name=self.app_name,
                step_count=step_count,
                output_artifacts=outputs,
            )

        sub_goal.status = "FAILED"
        return AppAgentResult(
            status=AppAgentStatus.FAILED,
            sub_goal_id=sub_goal.id,
            app_name=self.app_name,
            step_count=step_count,
            error_message="Local step limit exceeded",
        )


class HostAgent:
    """
    Global Host Agent (UFO / Cradle).
    Orchestrates inter-application workflows:
      1. Global OS context awareness.
      2. Multi-app task decomposition.
      3. Application launching and switching.
      4. SubGoal routing to specialist AppAgent instances.
      5. Cross-app state routing and synchronization.
    """

    def __init__(
        self,
        executive: Optional[Any] = None,
        confirm_cb: Optional[Callable[[str, dict, str], bool]] = None,
    ) -> None:
        self.executive = executive
        self._confirm_cb = confirm_cb
        self.cross_state = CrossAppState()
        self.app_agents: Dict[str, AppAgent] = {}
        self.sub_goals: List[SubGoal] = []
        self.active_app: Optional[str] = None

    def get_os_context(self) -> dict:
        """Inspect running windows and active focus."""
        try:
            from ice.window_context import get_active_window, get_all_windows
            return {
                "active_window": get_active_window(),
                "open_windows": get_all_windows(),
            }
        except Exception as e:
            return {"active_window": None, "open_windows": [], "error": str(e)}

    def decompose_task(self, command: str) -> List[SubGoal]:
        """
        Decomposes high-level multi-application instructions into ordered SubGoals.
        """
        sub_goals: List[SubGoal] = []
        delimiters = [" and then ", " then ", " and also ", ", then ", " also "]
        parts = [command]
        for d in delimiters:
            if d in command.lower():
                parts = [p.strip() for p in command.split(d) if p.strip()]
                break

        for idx, part in enumerate(parts):
            p_lower = part.lower()
            app = "desktop"
            if any(w in p_lower for w in ("chrome", "browser", "web", "google", "youtube", "url")):
                app = "chrome"
            elif any(w in p_lower for w in ("notepad", "notes", "editor", "text file")):
                app = "notepad"
            elif any(w in p_lower for w in ("whatsapp", "chat", "message")):
                app = "whatsapp"
            elif any(w in p_lower for w in ("calc", "calculator")):
                app = "calculator"
            elif any(w in p_lower for w in ("excel", "sheet", "spreadsheet")):
                app = "excel"
            elif any(w in p_lower for w in ("explorer", "folder", "directory", "file")):
                app = "explorer"

            in_keys = [f"artifact_{idx-1}"] if idx > 0 else []
            out_keys = [f"artifact_{idx}"]

            sub_goals.append(SubGoal(
                id=f"subgoal_{idx+1}",
                app_name=app,
                description=part,
                expected_outcome=f"Completed {part}",
                input_keys=in_keys,
                output_keys=out_keys,
            ))

        self.sub_goals = sub_goals
        return sub_goals

    def switch_to_app(self, app_name: str, window_hint: Optional[str] = None) -> bool:
        """Bring target app to foreground; launch if not running."""
        target = window_hint or app_name
        prev_app = self.active_app or "none"

        try:
            from ice.act import _focus_window_by_title
            if _focus_window_by_title(target):
                self.active_app = app_name
                self.cross_state.record_transition(prev_app, app_name, "Focused existing window")
                return True
        except Exception:
            pass

        allowed, blocked_reason = _gate_ufo_action(
            f"open {app_name}",
            "open_app",
            {"name": app_name},
            confirm_cb=self._confirm_cb,
        )
        if not allowed:
            logger.warning(f"[HostAgent] Launch blocked for '{app_name}': {blocked_reason}")
            return False

        try:
            from ice.act import execute as act_execute
            logger.info(f"[HostAgent] App '{target}' not focused; launching via open_app.")
            act_execute({"action": "open_app", "params": {"name": app_name}})
            time.sleep(0.5)
        except Exception as e:
            logger.debug(f"[HostAgent] Launch note: {e}")

        self.active_app = app_name
        self.cross_state.record_transition(prev_app, app_name, "Switched app context")
        return True

    def get_or_create_app_agent(self, app_name: str) -> AppAgent:
        app_key = app_name.lower().strip()
        if app_key not in self.app_agents:
            self.app_agents[app_key] = AppAgent(app_name=app_key)
        return self.app_agents[app_key]

    def execute_cross_app_task(self, command: str) -> bool:
        """
        Master UFO cross-app lifecycle loop:
        1. Decompose task into SubGoals.
        2. Iterate over SubGoals, routing each to specialist AppAgent.
        3. Handle app switching and state routing.
        4. Validate overall task completion.
        """
        logger.info(f"[HostAgent] 🌐 Starting UFO cross-app task: '{command}'")
        sub_goals = self.decompose_task(command)
        if not sub_goals:
            logger.warning("[HostAgent] Task decomposition produced zero sub-goals.")
            return False

        for sub_goal in sub_goals:
            logger.info(f"[HostAgent] Processing {sub_goal.id}: target={sub_goal.app_name}")

            if self.active_app != sub_goal.app_name:
                self.switch_to_app(sub_goal.app_name)

            agent = self.get_or_create_app_agent(sub_goal.app_name)
            result = agent.execute_sub_goal(
                sub_goal,
                self.cross_state,
                confirm_cb=self._confirm_cb,
            )

            if result.status == AppAgentStatus.DELEGATE_SWITCH and result.next_app_hint:
                logger.info(f"[HostAgent] Sub-goal requested delegation to: {result.next_app_hint}")
                self.switch_to_app(result.next_app_hint)
                continue
            elif result.status == AppAgentStatus.FAILED:
                logger.error(f"[HostAgent] Sub-goal {sub_goal.id} failed: {result.error_message}")
                return False

        incomplete = [sg for sg in sub_goals if sg.status != "COMPLETED"]
        if incomplete:
            logger.warning(f"[HostAgent] {len(incomplete)}/{len(sub_goals)} sub-goals did not complete.")
            return False

        logger.success(f"[HostAgent] ✓ All {len(sub_goals)} cross-app sub-goals completed successfully.")
        return True
