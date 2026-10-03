"""
ice/uia.py
──────────
General-Purpose Windows UI Automation (UIA) adapter for Ice AI.

This module reads the Windows Accessibility / MSAA tree to find and interact
with real controls in ANY Windows application — not just a browser or WhatsApp.

Why this beats vision-only agents:
- Reads actual button labels, roles, and states from the OS
- No YOLO inference needed for simple click-on-a-button tasks
- Works even when UI is partially obscured or scaled
- Returns ground-truth confirmation of focus / state changes

Supported actions:
    click        → click a named control
    type         → type into a named Edit field
    get_text     → read text from a control
    find_control → find a control by name/type
    list_controls → list all controls in the active window

Integrates with:
    - ExecutorAgent (tool='uia') via execute_uia_action()
    - ToolRouter: can be selected when active_app is a known Windows app
"""

from __future__ import annotations

import threading
import time
from typing import Any

from loguru import logger

# ── STA Thread wrapper (pywinauto requires STA COM) ──────────────────────────

_lock = threading.Lock()
_sta_thread: threading.Thread | None = None
_sta_result: Any = None
_sta_exc: Exception | None = None


def _run_in_sta(fn, *args, **kwargs) -> Any:
    """Run a pywinauto call on a dedicated STA thread."""
    global _sta_result, _sta_exc
    result_holder: list = []
    exc_holder: list = []

    def _worker():
        try:
            import pythoncom
            pythoncom.CoInitialize()
            result_holder.append(fn(*args, **kwargs))
        except Exception as e:
            exc_holder.append(e)
        finally:
            try:
                import pythoncom
                pythoncom.CoUninitialize()
            except Exception:
                pass

    t = threading.Thread(target=_worker, daemon=True)
    t.start()
    t.join(timeout=10)
    if exc_holder:
        raise exc_holder[0]
    if result_holder:
        return result_holder[0]
    raise TimeoutError("UIA STA thread timed out")


# ── Window Discovery ──────────────────────────────────────────────────────────

def _get_active_window():
    """Return the pywinauto wrapper for the currently active/foreground window."""
    from pywinauto import Desktop
    windows = Desktop(backend="uia").windows()
    # Find the foreground window
    import ctypes
    hwnd = ctypes.windll.user32.GetForegroundWindow()
    for w in windows:
        try:
            if w.handle == hwnd:
                return w
        except Exception:
            pass
    # Fallback: first visible window
    for w in windows:
        try:
            if w.is_visible():
                return w
        except Exception:
            pass
    return None


def _find_window_by_title(title_fragment: str):
    """Find a window whose title contains the given fragment (case-insensitive)."""
    from pywinauto import Desktop, Application
    fragment = title_fragment.lower()

    # Strategy 1: Desktop enumeration
    for w in Desktop(backend="uia").windows():
        try:
            if fragment in (w.window_text() or "").lower():
                return w
        except Exception:
            pass

    # Strategy 2: Application.connect
    try:
        app = Application(backend="uia").connect(title_re=f"(?i).*{title_fragment}.*", timeout=2)
        return app.top_window()
    except Exception:
        pass

    return None


# ── Control Discovery ─────────────────────────────────────────────────────────

_CLICKABLE_TYPES = ("Button", "MenuItem", "ListItem", "TabItem", "Hyperlink",
                    "RadioButton", "CheckBox", "ComboBox", "TreeItem")
_TEXT_INPUT_TYPES = ("Edit", "Document", "Text")


def _find_control(window: Any, name: str, control_type: str | None = None) -> Any | None:
    """Find a control by name (exact, then fuzzy), optionally filtered by type."""
    name_lower = name.lower()

    search_types = [control_type] if control_type else list(_CLICKABLE_TYPES) + list(_TEXT_INPUT_TYPES)
    for ctype in search_types:
        # Exact match
        try:
            spec = window.child_window(title=name, control_type=ctype)
            if spec.exists(timeout=0.5):
                return spec.wrapper_object()
        except Exception:
            pass
        # Fuzzy match
        try:
            spec = window.child_window(title_re=f"(?i).*{name}.*", control_type=ctype)
            if spec.exists(timeout=0.5):
                ctrl = spec.wrapper_object()
                return ctrl
        except Exception:
            pass
    return None


def list_controls(window_title: str | None = None) -> list[dict]:
    """
    List all interactive controls in the active or named window.
    Returns a list of {name, type, rect} dicts.
    """
    def _do():
        w = _find_window_by_title(window_title) if window_title else _get_active_window()
        if w is None:
            return []
        results = []
        for ctype in _CLICKABLE_TYPES + _TEXT_INPUT_TYPES:
            try:
                for ctrl in w.descendants(control_type=ctype):
                    try:
                        if ctrl.is_visible() and ctrl.is_enabled():
                            rect = ctrl.rectangle()
                            results.append({
                                "name": ctrl.window_text() or ctrl.element_info.name or "",
                                "type": ctype,
                                "rect": {
                                    "left": rect.left, "top": rect.top,
                                    "right": rect.right, "bottom": rect.bottom
                                }
                            })
                    except Exception:
                        pass
            except Exception:
                pass
        return results

    try:
        return _run_in_sta(_do)
    except Exception as e:
        logger.warning(f"[UIA] list_controls failed: {e}")
        return []


# ── Action Executors ──────────────────────────────────────────────────────────

def click_control(name: str, window_title: str | None = None) -> bool:
    """Click a control by its accessible name."""
    def _do():
        w = _find_window_by_title(window_title) if window_title else _get_active_window()
        if w is None:
            logger.warning("[UIA] No window found for click_control")
            return False
        ctrl = _find_control(w, name, control_type=None)
        if ctrl is None:
            logger.warning(f"[UIA] Control not found: '{name}'")
            return False
        try:
            ctrl.set_focus()
        except Exception:
            pass
        try:
            ctrl.click_input()
            logger.info(f"[UIA] Clicked: '{name}'")
            return True
        except Exception as e:
            logger.warning(f"[UIA] click_input failed: {e}")
            # Fallback: invoke pattern
            try:
                ctrl.invoke()
                return True
            except Exception:
                pass
        return False

    try:
        return bool(_run_in_sta(_do))
    except Exception as e:
        logger.error(f"[UIA] click_control error: {e}")
        return False


def type_into(name: str, text: str, enter: bool = False, window_title: str | None = None) -> bool:
    """Type text into a named Edit/Document control."""
    def _do():
        w = _find_window_by_title(window_title) if window_title else _get_active_window()
        if w is None:
            return False
        ctrl = _find_control(w, name, control_type=None)
        if ctrl is None:
            logger.warning(f"[UIA] Text field not found: '{name}'")
            return False
        try:
            ctrl.set_focus()
            ctrl.click_input()
        except Exception:
            pass
        try:
            ctrl.set_edit_text(text)
        except Exception:
            try:
                ctrl.type_keys(text, with_spaces=True)
            except Exception as e:
                logger.warning(f"[UIA] type_into failed: {e}")
                return False
        if enter:
            try:
                ctrl.type_keys("{ENTER}")
            except Exception:
                import pyautogui
                pyautogui.press("enter")
        logger.info(f"[UIA] Typed '{text[:40]}' into '{name}'")
        return True

    try:
        return bool(_run_in_sta(_do))
    except Exception as e:
        logger.error(f"[UIA] type_into error: {e}")
        return False


def get_text(name: str, window_title: str | None = None) -> str:
    """Read text from a named control."""
    def _do():
        w = _find_window_by_title(window_title) if window_title else _get_active_window()
        if w is None:
            return ""
        ctrl = _find_control(w, name)
        if ctrl is None:
            return ""
        try:
            return ctrl.window_text() or ctrl.get_value() or ""
        except Exception:
            return ""

    try:
        return _run_in_sta(_do)
    except Exception as e:
        logger.warning(f"[UIA] get_text error: {e}")
        return ""


# ── Main Dispatcher ───────────────────────────────────────────────────────────

_UIA_APPS = {
    "calculator", "calc",
    "notepad",
    "explorer", "file explorer",
    "wordpad",
    "paint",
    "settings",
    "task manager",
    "control panel",
    "snipping tool",
    "sticky notes",
    "clock",
    "photos",
    "movies & tv",
    "groove music",
    "microsoft store",
    "xbox",
    "teams",
    "outlook",
    "excel",
    "word",
    "powerpoint",
    "onenote",
    "visual studio code",
    "vscode",
}


def should_use_uia(active_app: str) -> bool:
    """Return True if the active app is a known Windows app where UIA is better than vision."""
    return any(term in (active_app or "").lower() for term in _UIA_APPS)


def execute_uia_action(action_dict: dict[str, Any], hint: str = "") -> bool | None:
    """
    Execute an action using Windows UIA if the app is a known UIA-friendly target.

    Returns:
        True   → action succeeded via UIA
        False  → action failed via UIA
        None   → UIA not applicable for this app/action (fall through to pyautogui)
    """
    action = action_dict.get("action", "")
    params = action_dict.get("params", {})

    if action not in {"click", "type", "batch"}:
        return None

    # Check if we have a named control target
    control_name = params.get("label") or params.get("text") or params.get("name", "")
    window_title = params.get("window_title")

    if action == "click" and control_name:
        result = click_control(control_name, window_title=window_title)
        logger.info(f"[UIA] click_control('{control_name}') = {result}")
        return result

    if action == "type" and control_name:
        text = params.get("text", "")
        enter = params.get("enter", False)
        result = type_into(control_name, text, enter=enter, window_title=window_title)
        return result

    if action == "batch":
        sub_results = []
        for sub in params.get("actions", []):
            r = execute_uia_action(sub, hint=hint)
            if r is False:
                return False
            sub_results.append(r)
        # If all sub-actions returned None, not applicable
        if all(r is None for r in sub_results):
            return None
        return True

    return None  # Not applicable
