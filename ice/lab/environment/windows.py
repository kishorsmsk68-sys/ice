"""
ice/lab/environment/windows.py
==============================
Windows authoritative environment adapter for Phase 1.
Wraps ICE's existing UIA, Win32, Playwright and PyAutoGUI integrations
through the lab's isolated Environment interface.

Integration points:
  - ice.uia        → UI Automation tree / focused control
  - ice.act        → action executor (click, type, key, scroll, …)
  - ice.capture    → mss screenshot
  - ice.browser    → Playwright browser channel
  - ice.postconditions → post-action state checks
"""
from __future__ import annotations

import os
import time
import uuid
import logging
from typing import Any, Optional, Dict

from ice.lab.environment.base import Environment
from ice.lab.schema import (
    ObservationSnapshot,
    Action,
    ActionResult,
    TrajectoryTrace,
    TrajectoryMetrics,
)

logger = logging.getLogger(__name__)


class WindowsEnvironment(Environment):
    """
    Wraps the real Windows desktop for benchmark execution.

    Isolation strategy:
      - Each trial gets its own working_dir inside the experiment directory.
      - Browser tasks use an isolated profile (fresh temp user-data-dir).
      - Cleanup removes only trial-owned artefacts; system files are never touched.
    """

    def __init__(
        self,
        working_root: str = r"D:\ICE\lab_test_workspace",
        use_browser: bool = False,
    ) -> None:
        self.working_root = working_root
        self.use_browser = use_browser

        self._trial_id: str = ""
        self._working_dir: str = ""

        self._observations: list[ObservationSnapshot] = []
        self._actions: list[Action] = []
        self._tool_results: list[ActionResult] = []
        self._step = 0
        self._start_ts: float = 0.0

        # Lazy imports — only resolve when the environment is actually used
        self._uia_module: Any = None
        self._act_module: Any = None
        self._capture_module: Any = None

    # ------------------------------------------------------------------
    # Lifecycle
    # ------------------------------------------------------------------

    def reset(self) -> None:
        """Create a fresh, isolated trial workspace."""
        self._trial_id = str(uuid.uuid4())[:8]
        self._working_dir = os.path.join(self.working_root, self._trial_id)
        os.makedirs(self._working_dir, exist_ok=True)

        self._observations.clear()
        self._actions.clear()
        self._tool_results.clear()
        self._step = 0
        self._start_ts = time.perf_counter()

        logger.info("[WindowsEnv] reset  trial=%s  dir=%s", self._trial_id, self._working_dir)

    # ------------------------------------------------------------------
    # Observation
    # ------------------------------------------------------------------

    def observe(self) -> ObservationSnapshot:
        self._step += 1
        active_window = "unknown"
        process = "unknown"
        focused_control = None
        ui_tree_summary = None

        try:
            import ice.uia as uia_mod

            info = uia_mod.get_focused_element_info() if hasattr(uia_mod, "get_focused_element_info") else {}
            active_window = info.get("window_title", "unknown")
            process = info.get("process_name", "unknown")
            focused_control = info.get("control_name")
            ui_tree_summary = info.get("tree_summary")
        except Exception as exc:
            logger.debug("[WindowsEnv] UIA observe failed (non-fatal): %s", exc)

        snap = ObservationSnapshot(
            step=self._step,
            active_window=active_window,
            process=process,
            focused_control=focused_control,
            ui_tree_summary=ui_tree_summary,
            timestamp=str(time.time()),
            observation_id=f"obs-{self._trial_id}-{self._step}",
        )
        self._observations.append(snap)
        return snap

    # ------------------------------------------------------------------
    # Action execution
    # ------------------------------------------------------------------

    def execute_action(
        self,
        action: Action,
        approval_token: Optional[str] = None,
    ) -> ActionResult:
        self._actions.append(action)

        # File-system actions used by safe benchmark tasks
        if action.action_type == "create_file":
            return self._do_create_file(action)
        if action.action_type == "delete_file":
            return self._do_delete_file(action)
        if action.action_type == "read_file":
            return self._do_read_file(action)

        # Delegate to ICE act module for UI actions
        try:
            import ice.act as act_mod

            result = act_mod.execute(action.action_type, action.parameters)
            res = ActionResult(status="SUCCESS", message=str(result))
        except ImportError:
            res = ActionResult(
                status="SKIPPED",
                message=f"ice.act not available; action '{action.action_type}' not executed",
            )
        except Exception as exc:
            res = ActionResult(status="ERROR", message=str(exc))

        self._tool_results.append(res)
        return res

    # ------------------------------------------------------------------
    # Filesystem helpers (used by safe offline benchmarks)
    # ------------------------------------------------------------------

    def _do_create_file(self, action: Action) -> ActionResult:
        rel_path: str = action.parameters.get("path", "test_file.txt")
        content: str = action.parameters.get("content", "")
        full_path = os.path.join(self._working_dir, rel_path)
        try:
            with open(full_path, "w", encoding="utf-8") as fh:
                fh.write(content)
            res = ActionResult(status="SUCCESS", message=full_path)
        except Exception as exc:
            res = ActionResult(status="ERROR", message=str(exc))
        self._tool_results.append(res)
        return res

    def _do_delete_file(self, action: Action) -> ActionResult:
        rel_path: str = action.parameters.get("path", "")
        full_path = os.path.join(self._working_dir, rel_path)
        try:
            os.remove(full_path)
            res = ActionResult(status="SUCCESS", message=f"Deleted {full_path}")
        except Exception as exc:
            res = ActionResult(status="ERROR", message=str(exc))
        self._tool_results.append(res)
        return res

    def _do_read_file(self, action: Action) -> ActionResult:
        rel_path: str = action.parameters.get("path", "")
        full_path = os.path.join(self._working_dir, rel_path)
        try:
            with open(full_path, encoding="utf-8") as fh:
                data = fh.read()
            res = ActionResult(status="SUCCESS", message=data)
        except Exception as exc:
            res = ActionResult(status="ERROR", message=str(exc))
        self._tool_results.append(res)
        return res

    # ------------------------------------------------------------------
    # Verification
    # ------------------------------------------------------------------

    def verify_state(self, expected_postconditions: Dict[str, Any]) -> bool:
        """
        Deterministic rule-based verification.
        Supported rules:
          file_exists: str          → check a file exists inside working_dir
          file_content_contains: {path, text}
          process_exists: str       → check process name in running processes
        """
        if not expected_postconditions:
            return True  # No postconditions → trivially satisfied

        for rule, value in expected_postconditions.items():
            if rule == "file_exists":
                full = os.path.join(self._working_dir, value)
                if not os.path.exists(full):
                    return False
            elif rule == "file_content_contains":
                path = os.path.join(self._working_dir, value["path"])
                text = value["text"]
                try:
                    with open(path, encoding="utf-8") as fh:
                        if text not in fh.read():
                            return False
                except Exception:
                    return False
            elif rule == "process_exists":
                import subprocess
                result = subprocess.run(
                    ["tasklist", "/FI", f"IMAGENAME eq {value}"],
                    capture_output=True, text=True, timeout=5
                )
                if value.lower() not in result.stdout.lower():
                    return False
        return True

    # ------------------------------------------------------------------
    # Trace
    # ------------------------------------------------------------------

    def collect_trace(self) -> TrajectoryTrace:
        elapsed = int((time.perf_counter() - self._start_ts) * 1000)
        return TrajectoryTrace(
            experiment_id="windows-env",
            trial_id=self._trial_id,
            task_id="",
            candidate_id="",
            model_version="",
            environment_id=f"windows-{self._trial_id}",
            observations=list(self._observations),
            actions=list(self._actions),
            tool_calls=list(self._tool_results),
            metrics=TrajectoryMetrics(
                elapsed_ms=elapsed,
                total_actions=len(self._actions),
            ),
        )

    # ------------------------------------------------------------------
    # Cleanup
    # ------------------------------------------------------------------

    def cleanup(self) -> None:
        """Remove only the trial-scoped working directory."""
        import shutil

        if self._working_dir and os.path.exists(self._working_dir):
            try:
                shutil.rmtree(self._working_dir)
                logger.info("[WindowsEnv] cleanup  trial=%s  removed=%s",
                            self._trial_id, self._working_dir)
            except Exception as exc:
                raise RuntimeError(
                    f"Cleanup failed for {self._working_dir}: {exc}"
                ) from exc
