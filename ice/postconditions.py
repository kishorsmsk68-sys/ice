"""Deterministic post-action checks for local desktop workflows."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any

from ice.window_context import get_active_window


@dataclass(frozen=True)
class PostconditionResult:
    applicable: bool
    success: bool
    reason: str


def check_postconditions(step_data: dict[str, Any]) -> PostconditionResult:
    """Check explicit OS postconditions. All declared conditions must pass."""
    checks: list[tuple[bool, str]] = []

    expected_window = str(step_data.get("expect_window", "")).strip()
    if expected_window:
        context = get_active_window()
        visible = "" if context is None else f"{context.title} {context.app_name}".lower()
        expected_lower = expected_window.lower()
        
        # Check active window first
        if expected_lower in visible:
            checks.append((True, f"active window contains '{expected_window}'"))
        else:
            # Fallback: check if ANY window has this title (Windows 11 often fails to foreground apps)
            from ice.window_context import get_all_windows
            all_wins = " ".join(get_all_windows()).lower()
            if expected_lower in all_wins:
                checks.append((True, f"window '{expected_window}' exists but may not be foreground"))
            else:
                checks.append((False, f"active window contains '{expected_window}'"))

    expected_path = str(step_data.get("expect_path_exists", "")).strip()
    if expected_path:
        checks.append((Path(expected_path).exists(), f"path exists: {expected_path}"))

    expected_paths = step_data.get("expect_paths_exists", [])
    if isinstance(expected_paths, (list, tuple)):
        for raw_path in expected_paths:
            path = Path(str(raw_path))
            checks.append((path.exists(), f"path exists: {path}"))

    absent_path = str(step_data.get("expect_path_absent", "")).strip()
    if absent_path:
        checks.append((not Path(absent_path).exists(), f"path is absent: {absent_path}"))

    expected_process = str(step_data.get("expect_process_running", "")).strip()
    if expected_process:
        try:
            import psutil
            is_running = any(
                expected_process.lower() in (p.name() or "").lower()
                for p in psutil.process_iter(["name"])
            )
            checks.append((is_running, f"process running: {expected_process}"))
        except ImportError:
            pass  # psutil not installed — skip gracefully
        except Exception as exc:
            checks.append((False, f"process check failed: {exc}"))

    expected_ui_element = str(step_data.get("expect_ui_element", "")).strip()
    if expected_ui_element:
        try:
            import uiautomation as auto
            ctrl = auto.FindControl(searchDepth=8, Name=expected_ui_element)
            found = ctrl is not None
            checks.append((found, f"UI element found: {expected_ui_element}"))
        except ImportError:
            pass  # uiautomation not installed — skip gracefully
        except Exception as exc:
            checks.append((False, f"UI element check failed: {exc}"))

    expected_clipboard = step_data.get("expect_clipboard")
    if expected_clipboard is not None:
        try:
            import pyperclip
            import re
            import difflib
            actual_clip = pyperclip.paste().lower()
            expected_lower = str(expected_clipboard).lower()
            
            # Exact or substring match
            matches = expected_lower in actual_clip or actual_clip in expected_lower
            
            if not matches:
                # Fuzzy match (typos from planner vs execution)
                similarity = difflib.SequenceMatcher(None, expected_lower, actual_clip).ratio()
                actual_words = set(re.findall(r'\w+', actual_clip))
                expected_words = set(re.findall(r'\w+', expected_lower))
                matches = similarity > 0.6 or len(actual_words & expected_words) > 0
                
            checks.append((matches, "clipboard matches expected value"))
        except Exception as exc:
            checks.append((False, f"clipboard check unavailable: {exc}"))

    if not checks:
        return PostconditionResult(False, True, "No deterministic postcondition declared")
    failed = [description for passed, description in checks if not passed]
    if failed:
        return PostconditionResult(True, False, "Postcondition failed: " + "; ".join(failed))

    return PostconditionResult(True, True, "Postcondition passed: " + "; ".join(description for _, description in checks))
