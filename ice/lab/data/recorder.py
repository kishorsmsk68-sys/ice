"""
ice/lab/data/recorder.py
========================
Live interaction trajectory recorder connecting Executive (OODA+ loop)
to TrajectoryStore for dataset curation and model fine-tuning.
"""
from __future__ import annotations

import json
import logging
import os
import tempfile
import threading
import time
import uuid
from dataclasses import asdict
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple, Union

from ice.lab.schema import (
    Action,
    ActionResult,
    FailureTaxonomy,
    ObservationSnapshot,
    TrajectoryMetrics,
    TrajectoryTrace,
)
from ice.lab.data.store import TrajectoryAlreadyExists, TrajectoryRecord, TrajectoryStore

logger = logging.getLogger(__name__)

try:
    import psutil
    _HAS_PSUTIL = True
except ImportError:
    _HAS_PSUTIL = False


def _sanitize_value(val: Any, depth: int = 0) -> Any:
    """Recursively converts objects to JSON-serializable primitives."""
    if depth > 6:
        return str(val)
    if val is None or isinstance(val, (str, int, float, bool)):
        return val
    if hasattr(val, "value"):  # Enum
        return val.value
    if isinstance(val, Path):
        return str(val)
    if isinstance(val, (list, tuple, set)):
        return [_sanitize_value(v, depth + 1) for v in val]
    if isinstance(val, dict):
        return {str(k): _sanitize_value(v, depth + 1) for k, v in val.items()}
    if hasattr(val, "__dict__"):
        return _sanitize_value(val.__dict__, depth + 1)
    return str(val)


def _serialize_active_window(window_data: Any) -> Tuple[str, str, Dict[str, Any]]:
    """Extracts (title, process, raw_dict) from active_window data."""
    if isinstance(window_data, dict):
        title = str(window_data.get("title") or window_data.get("name") or "")
        process = str(window_data.get("process") or window_data.get("process_name") or "")
        return title, process, _sanitize_value(window_data)
    elif isinstance(window_data, str):
        return window_data, "", {"title": window_data}
    elif hasattr(window_data, "__dict__"):
        d = getattr(window_data, "__dict__", {})
        title = str(d.get("title", ""))
        process = str(d.get("process", ""))
        return title, process, _sanitize_value(d)
    return "", "", {}


def _serialize_ui_elements(elements: Any) -> Tuple[Optional[str], List[Dict[str, Any]]]:
    """Builds a semantic summary string and sanitized list of detected UI elements."""
    if isinstance(elements, list) and elements:
        sanitized = [_sanitize_value(e) for e in elements[:50]]
        summaries = []
        for i, el in enumerate(elements[:10]):
            if isinstance(el, dict):
                label = el.get("name") or el.get("label") or el.get("text") or el.get("type", "element")
                role = el.get("role") or el.get("type", "")
                summaries.append(f"[{i}] {role} '{label}'" if role else f"[{i}] '{label}'")
            else:
                summaries.append(f"[{i}] '{str(el)[:20]}'")
        summary_str = f"{len(elements)} elements: " + ", ".join(summaries)
        if len(elements) > 10:
            summary_str += f" ... (+{len(elements)-10} more)"
        return summary_str, sanitized
    elif isinstance(elements, str):
        return elements, []
    return None, []


def _convert_snapshot(step: int, snapshot: Any) -> ObservationSnapshot:
    """Converts a StateSnapshot, ObservationSnapshot, dict, or object to ObservationSnapshot."""
    if isinstance(snapshot, ObservationSnapshot):
        return snapshot

    ts_now = time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())

    if isinstance(snapshot, dict):
        title, proc, raw_win = _serialize_active_window(snapshot.get("active_window"))
        summary, el_list = _serialize_ui_elements(snapshot.get("detected_elements"))
        return ObservationSnapshot(
            step=step,
            active_window=title,
            process=proc,
            focused_control=snapshot.get("focused_control"),
            ui_tree_summary=snapshot.get("ui_tree_summary") or summary,
            timestamp=str(snapshot.get("timestamp") or ts_now),
            observation_id=str(snapshot.get("observation_id") or f"obs_{step}_{uuid.uuid4().hex[:6]}"),
            extra={"detected_elements": el_list, "raw_window": raw_win},
        )

    # StateSnapshot duck-typing
    title, proc, raw_win = _serialize_active_window(getattr(snapshot, "active_window", None))
    summary, el_list = _serialize_ui_elements(getattr(snapshot, "detected_elements", None))

    ts = getattr(snapshot, "timestamp", None)
    if isinstance(ts, (int, float)):
        timestamp_str = time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime(ts))
    else:
        timestamp_str = ts_now

    recent_obs = getattr(snapshot, "recent_observations", None)
    if recent_obs and hasattr(recent_obs[-1], "observation_id"):
        obs_id = str(recent_obs[-1].observation_id)
    else:
        obs_id = f"obs_{step}_{uuid.uuid4().hex[:6]}"

    focused_ctrl = None
    if hasattr(snapshot, "get_belief") and callable(snapshot.get_belief):
        try:
            focused_ctrl = snapshot.get_belief("focused_control")
        except Exception:
            focused_ctrl = None

    extra = {
        "version": getattr(snapshot, "version", 1),
        "failure_streak": getattr(snapshot, "failure_streak", 0),
        "detected_elements": el_list,
        "raw_window": raw_win,
    }

    return ObservationSnapshot(
        step=step,
        active_window=title,
        process=proc,
        focused_control=str(focused_ctrl) if focused_ctrl is not None else None,
        ui_tree_summary=summary,
        timestamp=timestamp_str,
        observation_id=obs_id,
        extra=extra,
    )


def _convert_action(step: int, action: Any) -> Action:
    """Converts a KernelAction, Action, dict, or object to Action."""
    if isinstance(action, Action):
        return action

    if isinstance(action, dict):
        act_type = str(action.get("action_type") or action.get("action") or "unknown")
        params = dict(action.get("params") or action.get("parameters") or {})
        return Action(
            step=step,
            action_type=act_type,
            parameters=_sanitize_value(params),
            approval_token=action.get("approval_token"),
        )

    # KernelAction duck-typing
    act_type = str(getattr(action, "action_type", "unknown"))
    raw_params = getattr(action, "params", {}) or {}
    params = dict(raw_params) if isinstance(raw_params, dict) else {"raw": str(raw_params)}

    # Preserve thought and safety metadata
    thought = getattr(action, "thought", "")
    if thought:
        params["_thought"] = thought
    risk_tier = getattr(action, "risk_tier", None)
    if risk_tier is not None:
        params["_risk_tier"] = risk_tier.name if hasattr(risk_tier, "name") else str(risk_tier)
    origin = getattr(action, "origin", None)
    if origin is not None:
        params["_origin"] = origin.name if hasattr(origin, "name") else str(origin)

    token = getattr(action, "approval_token", None)
    return Action(
        step=step,
        action_type=act_type,
        parameters=_sanitize_value(params),
        approval_token=token,
    )


def _convert_result(result: Any) -> ActionResult:
    """Converts verification result, execution tuple, or dict to ActionResult."""
    if isinstance(result, ActionResult):
        return result

    if isinstance(result, dict):
        exec_success = result.get("exec_success", result.get("success", True))
        verification = result.get("verification")
        if verification is not None:
            ver_status = getattr(verification, "status", None)
            ver_status_str = ver_status.value if hasattr(ver_status, "value") else str(ver_status)
            is_pass = (ver_status_str == "PASS")
            overall_success = bool(exec_success and is_pass)
            status = "SUCCESS" if overall_success else "FAIL"
            message = str(getattr(verification, "reason", "") or result.get("message", ""))
            tier = getattr(verification, "tier", None)
            extra = {
                "output": _sanitize_value(result.get("output")),
                "verification_status": ver_status_str,
                "tier": tier.value if hasattr(tier, "value") else str(tier) if tier else None,
            }
            return ActionResult(status=status, message=message, extra=extra)
        else:
            status = result.get("status", "SUCCESS" if exec_success else "FAIL")
            message = str(result.get("message") or result.get("reason") or "")
            extra = {k: _sanitize_value(v) for k, v in result.items() if k not in ("status", "message", "reason", "exec_success", "success")}
            return ActionResult(status=str(status), message=message, extra=extra)

    if isinstance(result, tuple) and len(result) == 2:
        exec_success, output = result
        status = "SUCCESS" if exec_success else "FAIL"
        message = str(output)[:300] if output else ""
        extra = {"output": _sanitize_value(output)} if output is not None else {}
        return ActionResult(status=status, message=message, extra=extra)

    # VerificationResult duck-typing
    if hasattr(result, "status") and hasattr(result, "reason"):
        ver_status = getattr(result, "status")
        ver_status_str = ver_status.value if hasattr(ver_status, "value") else str(ver_status)
        status = "SUCCESS" if ver_status_str == "PASS" else "FAIL"
        message = str(getattr(result, "reason", ""))
        tier = getattr(result, "tier", None)
        extra = {
            "verification_status": ver_status_str,
            "tier": tier.value if hasattr(tier, "value") else str(tier) if tier else None,
            "confidence": getattr(result, "confidence", 1.0),
        }
        return ActionResult(status=status, message=message, extra=extra)

    if isinstance(result, bool):
        return ActionResult(status="SUCCESS" if result else "FAIL", message="")

    return ActionResult(status="UNKNOWN", message=str(result))


class TrajectoryRecorder:
    """
    Live interaction trace recorder connecting Executive (OODA+ loop)
    to TrajectoryStore for dataset curation and model fine-tuning.
    """

    def __init__(
        self,
        store: Optional[TrajectoryStore] = None,
        data_dir: Optional[Union[str, Path]] = None,
    ) -> None:
        self._lock = threading.RLock()
        self._store = store or self._init_default_store(data_dir)
        self._current_trace: Optional[TrajectoryTrace] = None
        self._start_monotonic: float = 0.0
        self._first_action_monotonic: Optional[float] = None
        self._metrics = TrajectoryMetrics()
        self._last_saved_id: Optional[str] = None

    @property
    def store(self) -> TrajectoryStore:
        return self._store

    @property
    def current_trace(self) -> Optional[TrajectoryTrace]:
        return self._current_trace

    @property
    def is_recording(self) -> bool:
        return self._current_trace is not None

    @staticmethod
    def _init_default_store(data_dir: Optional[Union[str, Path]]) -> TrajectoryStore:
        candidates: List[Path] = []
        if data_dir is not None:
            p = Path(data_dir)
            if p.name == "trajectories":
                candidates.append(p.parent)
            else:
                candidates.append(p)

        candidates.append(Path(r"D:\ice\data_pipeline"))
        candidates.append(Path.cwd() / "data_pipeline")
        candidates.append(Path(tempfile.gettempdir()) / "ice_data_pipeline")

        for candidate in candidates:
            try:
                candidate.mkdir(parents=True, exist_ok=True)
                test_file = candidate / f".write_test_{uuid.uuid4().hex[:6]}"
                test_file.write_text("ok", encoding="utf-8")
                test_file.unlink(missing_ok=True)
                return TrajectoryStore(str(candidate))
            except Exception:
                continue

        emergency_dir = Path(tempfile.mkdtemp(prefix="ice_trajectories_"))
        return TrajectoryStore(str(emergency_dir))

    def start_trace(
        self,
        task_id: str,
        prompt: str,
        experiment_id: str = "live_interaction",
        candidate_id: str = "champion",
        model_version: str = "ice-v1",
        environment_id: str = "windows_desktop",
        trial_id: Optional[str] = None,
    ) -> None:
        """Initializes a new recording trace."""
        with self._lock:
            tid = trial_id or f"trial_{task_id}_{int(time.time() * 1000)}_{uuid.uuid4().hex[:4]}"
            self._current_trace = TrajectoryTrace(
                experiment_id=experiment_id,
                trial_id=tid,
                task_id=task_id,
                candidate_id=candidate_id,
                model_version=model_version,
                environment_id=environment_id,
                observations=[],
                actions=[],
                tool_calls=[],
                result={"success": False, "verified": False, "prompt": prompt},
                failure=None,
                metrics=TrajectoryMetrics(),
            )
            self._start_monotonic = time.monotonic()
            self._first_action_monotonic = None
            self._metrics = TrajectoryMetrics()
            self._last_saved_id = None

    def record_step(
        self,
        step: int,
        snapshot: Any,
        action: Any,
        result: Any,
    ) -> None:
        """Records an OODA+ step: observation, decision action, and execution/verification result."""
        with self._lock:
            if self._current_trace is None:
                self.start_trace(
                    task_id=f"auto_{uuid.uuid4().hex[:6]}",
                    prompt="Auto-started trace",
                )

            now_mono = time.monotonic()
            if self._first_action_monotonic is None:
                self._first_action_monotonic = now_mono
                self._metrics.time_to_first_action_ms = int((now_mono - self._start_monotonic) * 1000)

            obs_obj = _convert_snapshot(step, snapshot)
            act_obj = _convert_action(step, action)
            res_obj = _convert_result(result)

            assert self._current_trace is not None
            self._current_trace.observations.append(obs_obj)
            self._current_trace.actions.append(act_obj)
            self._current_trace.tool_calls.append(res_obj)

            self._metrics.total_actions += 1
            if res_obj.status != "SUCCESS":
                self._metrics.invalid_actions += 1

    def finish_trace(
        self,
        success: bool,
        verified: bool,
        failure_code: Optional[str] = None,
        failure_origin: Optional[str] = None,
        failure_evidence: Optional[str] = None,
    ) -> Optional[str]:
        """Finalizes the trace, collects metrics, and persists to TrajectoryStore."""
        with self._lock:
            if self._current_trace is None:
                return self._last_saved_id

            now_mono = time.monotonic()
            self._metrics.elapsed_ms = max(1, int((now_mono - self._start_monotonic) * 1000))
            if self._metrics.time_to_first_action_ms == 0 and self._first_action_monotonic:
                self._metrics.time_to_first_action_ms = int((self._first_action_monotonic - self._start_monotonic) * 1000)

            if _HAS_PSUTIL:
                try:
                    proc = psutil.Process()
                    self._metrics.ram_used_mb = round(proc.memory_info().rss / (1024 * 1024), 2)
                    self._metrics.cpu_peak_percent = round(psutil.cpu_percent(interval=None), 2)
                except Exception:
                    pass

            self._current_trace.result["success"] = bool(success)
            self._current_trace.result["verified"] = bool(verified)

            if failure_code:
                origin = failure_origin or ("ENVIRONMENT_FAILURE" if "ENV" in str(failure_code) else "MODEL_FAILURE")
                evidence = failure_evidence or ""
                self._current_trace.failure = FailureTaxonomy(
                    code=str(failure_code),
                    description=f"Task ended with failure code: {failure_code}",
                    origin=origin,
                    evidence=evidence,
                )

            self._current_trace.metrics = self._metrics

            try:
                rec = self._store.save(self._current_trace)
                saved_id = rec.trajectory_id
            except TrajectoryAlreadyExists:
                self._current_trace.trial_id = f"{self._current_trace.trial_id}_{uuid.uuid4().hex[:4]}"
                rec = self._store.save(self._current_trace)
                saved_id = rec.trajectory_id
            except Exception as e:
                logger.error(f"[TrajectoryRecorder] Store save failed: {e}")
                try:
                    emergency_path = Path(tempfile.gettempdir()) / f"emergency_{self._current_trace.trial_id}.json"
                    emergency_path.write_text(json.dumps(asdict(self._current_trace), indent=2, default=str), encoding="utf-8")
                    saved_id = self._current_trace.trial_id
                except Exception:
                    saved_id = None

            self._last_saved_id = saved_id
            self._current_trace = None
            return saved_id
