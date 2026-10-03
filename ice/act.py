"""
ice/act.py
──────────
Production-grade action executor for Ice AI.

Translates parsed action dicts into real OS events via PyAutoGUI.
All handlers are fault-isolated — they log errors and return False
rather than raising, so the agent loop can decide how to continue.

Supported actions:
    click      → smooth human-like mouse movement + click
    double_click → double-click at coordinates
    right_click  → right-click at coordinates
    type       → keyboard type a string (clipboard paste for long/unicode text)
    scroll     → scroll wheel at current position
    hotkey     → press a key combination
    speak      → print/TTS output
    wait       → sleep for N seconds
    done       → no-op (signals loop termination)
    open_url   → open a URL in the default browser
    open_app   → launch a Windows application by name
    screenshot → capture and save a debug screenshot
    run_blender_script → execute python code inside blender headlessly
    batch      → execute a list of sub-actions in sequence (compound macro)
"""

from __future__ import annotations

import os
import subprocess
import time
import webbrowser
import glob
from typing import Any

# Make Windows Python DPI aware so PyAutoGUI uses physical pixels matching MSS screenshots
try:
    import ctypes
    ctypes.windll.shcore.SetProcessDpiAwareness(2) # PROCESS_PER_MONITOR_DPI_AWARE
except Exception:
    pass

import pyautogui
from loguru import logger

from ice.speak import say

# ── PyAutoGUI safety ──────────────────────────────────────────────────────────
pyautogui.FAILSAFE = True
pyautogui.PAUSE = 0.0   # We control timing ourselves for precision

# Get screen dimensions once at import time
_SW, _SH = pyautogui.size()


# ── Dispatcher ────────────────────────────────────────────────────────────────

def execute(action: dict[str, Any]) -> bool:
    """
    Execute a single parsed action dict.
    
    Args:
        action: Dict with keys 'action' and 'params'.
    
    Returns:
        True if the action completed successfully, False otherwise.
    """
    name = action.get("action", "")
    params = action.get("params", {})

    handlers = {
        "click":        _click,
        "double_click": _double_click,
        "right_click":  _right_click,
        "drag":         _drag,
        "type":         _type,
        "scroll":       _scroll,
        "hotkey":       _hotkey,
        "speak":        _speak,
        "wait":         _wait,
        "done":         _done,
        "open_url":     _open_url,
        "open_app":     _open_app,
        "new_tab":      _new_tab,
        "open_new_tab": _new_tab,
        "search_web":   _search_web,
        "screenshot":   _screenshot,
        "run_blender_script": _run_blender_script,
        "shortcut":     _done,  # No-op handler for shortcut fast-paths
        "batch":        _batch,  # Compound macro: executes a list of sub-actions sequentially
    }

    # First try browser-native execution if applicable
    from ice.browser import execute_browser_action
    if execute_browser_action(action):
        return True

    handler = handlers.get(name)
    if not handler:
        logger.error(f"[Act] Unknown action: '{name}'. Available: {list(handlers.keys())}")
        return False

    try:
        return handler(params)
    except pyautogui.FailSafeException:
        logger.critical("[Act] PyAutoGUI failsafe triggered (mouse at corner). Aborting!")
        raise
    except Exception as exc:
        logger.error(f"[Act] Error executing '{name}': {exc}")
        return False


# ── Coordinate validation ─────────────────────────────────────────────────────

def _clamp(x: int, y: int) -> tuple[int, int]:
    """Clamp coordinates to stay within screen bounds."""
    x = max(1, min(x, _SW - 1))
    y = max(1, min(y, _SH - 1))
    return x, y


def _validate_coords(params: dict[str, Any]) -> tuple[int, int] | None:
    """Extract and validate x,y from params. Returns None on failure."""
    x = params.get("x")
    y = params.get("y")
    if x is None or y is None:
        logger.error(f"[Act] Missing coordinates in params: {params}")
        return None
    try:
        x, y = _clamp(int(x), int(y))
        return x, y
    except (TypeError, ValueError) as e:
        logger.error(f"[Act] Invalid coordinates x={x}, y={y}: {e}")
        return None


# ── Action handlers ───────────────────────────────────────────────────────────

def _click(params: dict[str, Any]) -> bool:
    """Move to (x, y) with a smooth human-like curve and click."""
    coords = _validate_coords(params)
    if coords is None:
        return False
    x, y = coords
    button = params.get("button", "left")
    if button not in ("left", "right", "middle"):
        button = "left"

    logger.info(f"[Act] click({x}, {y}, button={button})")
    # Smooth movement with easing for naturalness
    pyautogui.moveTo(x, y, duration=0.2, tween=pyautogui.easeOutQuad)
    time.sleep(0.05)  # brief settle before click
    pyautogui.click(x, y, button=button)
    return True


def _double_click(params: dict[str, Any]) -> bool:
    """Double-click at (x, y)."""
    coords = _validate_coords(params)
    if coords is None:
        return False
    x, y = coords
    logger.info(f"[Act] double_click({x}, {y})")
    pyautogui.moveTo(x, y, duration=0.2, tween=pyautogui.easeOutQuad)
    time.sleep(0.05)
    pyautogui.doubleClick(x, y)
    return True


def _right_click(params: dict[str, Any]) -> bool:
    """Right-click at (x, y)."""
    coords = _validate_coords(params)
    if coords is None:
        return False
    x, y = coords
    logger.info(f"[Act] right_click({x}, {y})")
    pyautogui.moveTo(x, y, duration=0.2, tween=pyautogui.easeOutQuad)
    time.sleep(0.05)
    pyautogui.rightClick(x, y)
    return True


def _drag(params: dict[str, Any]) -> bool:
    """Click at (x, y) and drag by (dx, dy)."""
    coords = _validate_coords(params)
    if coords is None:
        return False
    x, y = coords
    dx = int(params.get("dx", 0))
    dy = int(params.get("dy", 0))
    
    logger.info(f"[Act] drag({x}, {y}) by dx={dx}, dy={dy}")
    # Move to start
    pyautogui.moveTo(x, y, duration=0.2, tween=pyautogui.easeOutQuad)
    time.sleep(0.05)
    
    # Drag to target
    target_x, target_y = _clamp(x + dx, y + dy)
    # Using mouseDown/mouseUp is often more reliable than pyautogui.drag in some OS environments
    pyautogui.mouseDown(x, y, button='left')
    time.sleep(0.1)
    pyautogui.moveTo(target_x, target_y, duration=0.4, tween=pyautogui.easeOutQuad)
    time.sleep(0.1)
    pyautogui.mouseUp(target_x, target_y, button='left')
    return True


def _focus_window_by_title(title_hint: str) -> bool:
    """Bring a window matching title_hint to foreground. Returns True on success."""
    try:
        import win32gui
        import win32con

        title_hint_lower = title_hint.lower()
        target_hwnd = None

        def _enum(hwnd, _):
            nonlocal target_hwnd
            if win32gui.IsWindowVisible(hwnd):
                t = win32gui.GetWindowText(hwnd).lower()
                if title_hint_lower in t:
                    target_hwnd = hwnd
            return True

        win32gui.EnumWindows(_enum, None)
        if target_hwnd:
            win32gui.ShowWindow(target_hwnd, win32con.SW_RESTORE)
            win32gui.SetForegroundWindow(target_hwnd)
            time.sleep(0.3)
            logger.info(f"[Act] Focused window matching '{title_hint}'")
            return True
        logger.warning(f"[Act] Could not find window matching '{title_hint}'")
        return False
    except Exception as e:
        logger.warning(f"[Act] Window focus failed: {e}")
        return False


def _type(params: dict[str, Any]) -> bool:
    """
    Type text into the focused field.
    Priority:
      1. If x,y coords provided → click to focus, then paste.
      2. If element_id is a string (window name) → bring that window to foreground.
      3. Otherwise → paste into current foreground window.
    Uses clipboard paste for reliability with unicode and long strings.
    """
    text = params.get("text", "")
    if not text:
        logger.warning("[Act] type: empty text — skipping.")
        return True

    x = params.get("x")
    y = params.get("y")
    element_id = params.get("element_id")

    if x is not None and y is not None:
        # Coords available — click to focus
        try:
            cx, cy = _clamp(int(x), int(y))
            logger.info(f"[Act] type: clicking ({cx}, {cy}) to focus first.")
            pyautogui.click(cx, cy)
            time.sleep(0.2)
        except Exception as e:
            logger.warning(f"[Act] type: failed to click focus coordinates: {e}")
    elif element_id is not None:
        # String element_id — treat as window title hint and bring it to foreground
        _focus_window_by_title(str(element_id))
    # else: no coords and no element_id — paste into current foreground window

    press_enter = params.get("enter", False)

    logger.info(f"[Act] type('{text[:60]}{'...' if len(text) > 60 else ''}')")

    # Use clipboard for all text — most reliable method
    try:
        import pyperclip
        pyperclip.copy(text)
        time.sleep(0.15)
        pyautogui.hotkey("ctrl", "v")
        time.sleep(0.15)
    except ImportError:
        # Fallback: pyautogui.write (ASCII only, may miss special chars)
        pyautogui.write(text, interval=0.03)

    if press_enter:
        time.sleep(0.05)
        pyautogui.press("enter")
    return True



def _scroll(params: dict[str, Any]) -> bool:
    """Scroll at current cursor position or specified coords."""
    direction = params.get("direction", "down")
    amount = max(1, min(int(params.get("amount", 3)), 20))
    clicks = amount if direction == "up" else -amount

    x = params.get("x")
    y = params.get("y")
    if x is not None and y is not None:
        x, y = _clamp(int(x), int(y))
        pyautogui.moveTo(x, y, duration=0.15)
        logger.info(f"[Act] scroll({x}, {y}, {direction}x{amount})")
    else:
        logger.info(f"[Act] scroll({direction}x{amount}) at cursor")

    pyautogui.scroll(clicks)
    return True


def _hotkey(params: dict[str, Any]) -> bool:
    """Press a key combination (e.g. Ctrl+C)."""
    keys = params.get("keys", [])
    if not keys:
        logger.error("[Act] hotkey: no keys specified.")
        return False
    logger.info(f"[Act] hotkey({'+'.join(str(k) for k in keys)})")
    pyautogui.hotkey(*[str(k) for k in keys])
    return True


def _speak(params: dict[str, Any]) -> bool:
    """Say text aloud via TTS or print."""
    text = params.get("text", "")
    if text:
        say(text)
    return True


def _wait(params: dict[str, Any]) -> bool:
    """Sleep for a given number of seconds (clamped to 0.1-15s)."""
    seconds = float(params.get("seconds", 1.0))
    seconds = max(0.1, min(seconds, 15.0))
    logger.info(f"[Act] wait({seconds}s)")
    time.sleep(seconds)
    return True


def _done(_params: dict[str, Any]) -> bool:
    """Signal that the current task is complete."""
    logger.info("[Act] done — task complete.")
    return True


def _open_url(params: dict[str, Any]) -> bool:
    """Open a URL in Microsoft Edge or system default browser."""
    url = params.get("url", "").strip()
    if not url:
        logger.error("[Act] open_url: no URL provided.")
        return False
    # Ensure URL has a scheme
    if not url.startswith(("http://", "https://")):
        url = "https://" + url
    logger.info(f"[Act] open_url({url})")
    
    # Strategy 1: Launch Microsoft Edge directly
    try:
        os.startfile(f"microsoft-edge:{url}")
        time.sleep(0.5)
        return True
    except Exception as exc:
        logger.debug(f"[Act] microsoft-edge protocol launch skipped: {exc}")

    # Strategy 2: System default browser
    try:
        webbrowser.open(url)
        time.sleep(0.5)
        return True
    except Exception as e:
        logger.error(f"[Act] open_url failed: {e}")
        return False


def _new_tab(params: dict[str, Any]) -> bool:
    """Open a new browser tab, optionally navigating to a URL."""
    url = params.get("url", "").strip()
    logger.info(f"[Act] new_tab(url={url or '<blank>'})")

    # Strategy 1: Browser-native / playwright
    try:
        from ice.browser import open_new_tab, goto_url, _page
        if _page is not None:
            if open_new_tab():
                if url:
                    time.sleep(0.2)
                    goto_url(url)
                return True
    except Exception as exc:
        logger.debug(f"[Act] Native new_tab skipped: {exc}")

    # Strategy 2: Foreground browser shortcut (Ctrl+T)
    try:
        pyautogui.hotkey("ctrl", "t")
        time.sleep(0.4)
        if url:
            if not url.startswith(("http://", "https://")):
                url = "https://" + url
            import pyperclip
            pyperclip.copy(url)
            time.sleep(0.1)
            pyautogui.hotkey("ctrl", "v")
            time.sleep(0.1)
            pyautogui.press("enter")
            time.sleep(0.8)
        return True
    except Exception as e:
        logger.error(f"[Act] new_tab failed: {e}")
        return False


def _search_web(params: dict[str, Any]) -> bool:
    """Perform a web search for a query string."""
    query = params.get("query") or params.get("text") or params.get("q", "")
    if not query:
        logger.error("[Act] search_web: no query specified.")
        return False
    from urllib.parse import quote_plus
    url = f"https://www.google.com/search?q={quote_plus(str(query).strip())}"
    return _open_url({"url": url})


def _open_app(params: dict[str, Any]) -> bool:
    """
    Launch a Windows application by name.
    Tries os.startfile first (handles registered apps), then falls back
    to typing the name into the Windows Start Menu (highly robust for fuzzy names).
    """
    name = params.get("name", "").strip()
    if not name:
        logger.error("[Act] open_app: no app name provided.")
        return False
    logger.info(f"[Act] open_app({name})")

    # Strategy 1: os.startfile (works for registered file types + app names with full path)
    try:
        os.startfile(name)
        time.sleep(0.5)
        return True
    except (OSError, WindowsError):
        pass

    # Strategy 2: Windows Start Menu search
    try:
        pyautogui.press("win")
        time.sleep(0.5)
        pyautogui.write(name, interval=0.03)
        time.sleep(1.0)  # Wait for search results to populate
        pyautogui.press("enter")
        time.sleep(2.0)  # Wait for app to launch
        return True
    except Exception as e:
        logger.error(f"[Act] open_app via start menu failed: {e}")
        return False


def _screenshot(params: dict[str, Any]) -> bool:
    """Capture a screenshot and save it."""
    try:
        from ice.capture import grab, save_debug
        img = grab()
        file_path = params.get("path")
        if file_path:
            os.makedirs(os.path.dirname(os.path.abspath(file_path)), exist_ok=True)
            img.save(file_path)
            logger.info(f"[Act] ✓ Screenshot saved to: {file_path}")
        else:
            name = params.get("name", "debug")
            save_debug(img, name)
        return True
    except Exception as e:
        logger.error(f"[Act] screenshot failed: {e}")
        return False


def _find_blender_exe() -> tuple[str, str] | None:
    """
    Find blender or blender-launcher executable.
    Returns (exe_path, cwd) tuple, or None if not found.
    """
    import shutil

    # 1. Standard installer: check PATH for 'blender'
    p = shutil.which("blender")
    if p:
        return (p, os.path.dirname(p))

    # 2. Microsoft Store / MSIX installer: blender-launcher.exe in WindowsApps alias dir
    store_dir = os.path.join(
        os.environ.get("LOCALAPPDATA", r"C:\Users\HP\AppData\Local"),
        r"Microsoft\WindowsApps"
    )
    launcher = os.path.join(store_dir, "blender-launcher.exe")
    if os.path.exists(launcher):
        return (launcher, store_dir)

    # 3. Also look in BlenderFoundation subfolder inside WindowsApps alias dir
    for item in os.listdir(store_dir) if os.path.isdir(store_dir) else []:
        if item.lower().startswith("blenderfoundation"):
            candidate = os.path.join(store_dir, item, "blender-launcher.exe")
            if os.path.exists(candidate):
                return (candidate, os.path.join(store_dir, item))

    # 4. Traditional install paths
    for pattern in [
        r"C:\Program Files\Blender Foundation\*\blender.exe",
        r"C:\Program Files (x86)\Blender Foundation\*\blender.exe",
        r"D:\Program Files\Blender Foundation\*\blender.exe",
    ]:
        matches = glob.glob(pattern)
        if matches:
            p = sorted(matches)[-1]
            return (p, os.path.dirname(p))

    return None


def _run_blender_script(params: dict[str, Any]) -> bool:
    """
    Execute a python script in Blender headlessly to generate 3D models.
    """
    script_code = params.get("script_code", "").strip()
    if not script_code:
        logger.error("[Act] run_blender_script: no script_code provided.")
        return False

    blender_info = _find_blender_exe()
    if not blender_info:
        logger.error("[Act] run_blender_script: Could not locate Blender.")
        say("I couldn't find Blender installed on your computer.")
        return False

    blender_path, blender_cwd = blender_info
    logger.info(f"[Act] Found Blender at: {blender_path} (cwd={blender_cwd})")

    # Save script to a temporary file
    temp_dir = os.path.join(os.environ.get("TEMP", r"C:\Temp"), "ice_blender")
    os.makedirs(temp_dir, exist_ok=True)
    script_path = os.path.join(temp_dir, "temp_render.py")
    output_path = os.path.join(temp_dir, "output.blend").replace("\\", "/")

    full_code = f"""import bpy
import sys

try:
{chr(10).join('    ' + line for line in script_code.split(chr(10)))}

    bpy.ops.wm.save_as_mainfile(filepath=r"{output_path}")
    print("SUCCESS: File saved to {output_path}")
except Exception as e:
    print("ERROR:", str(e))
    sys.exit(1)
"""
    try:
        # blender-launcher.exe spawns a child and exits immediately,
        # so we can't capture stdout. Instead poll for the output file.
        import time as _time

        # Write a done-flag sentinel too, so we know script completed
        sentinel_path = os.path.join(temp_dir, "done.flag")
        if os.path.exists(sentinel_path):
            os.remove(sentinel_path)
        if os.path.exists(output_path.replace("/", "\\")):
            os.remove(output_path.replace("/", "\\"))

        # Inject sentinel write at end of script
        sentinel_code = full_code + f'\nopen(r"{sentinel_path}", "w").write("done")\n'
        with open(script_path, "w", encoding="utf-8") as f:
            f.write(sentinel_code)

        # Launch blender-launcher — it spawns Blender as a child and exits
        subprocess.Popen(
            [blender_path, "-b", "-P", script_path],
            cwd=blender_cwd,
            creationflags=subprocess.CREATE_NO_WINDOW,
        )

        # Poll up to 90 seconds for the sentinel or output file
        logger.info("[Act] Waiting for Blender to finish (up to 90s)...")
        deadline = _time.time() + 90
        while _time.time() < deadline:
            _time.sleep(1.0)
            if os.path.exists(sentinel_path) or os.path.exists(output_path.replace("/", "\\")):
                break
        else:
            logger.error("[Act] Blender timed out after 90 seconds.")
            say("Blender took too long. Please try again.")
            return False

        logger.success(f"[Act] 3D model generated at {output_path}")
        os.startfile(output_path.replace("/", "\\"))
        return True

    except Exception as e:
        logger.error(f"[Act] run_blender_script exception: {e}")
        return False


# ── Compound Macro-Action ─────────────────────────────────────────────────────

def _batch(params: dict[str, Any]) -> bool:
    """
    Compound Macro-Action: execute a list of sub-actions sequentially in a
    single reasoning tick before returning control to the Verifier.

    This breaks the rigid 1-action-per-step constraint for atomic UI sequences
    such as Click -> Type -> Enter, allowing the agent to avoid the verification
    loop for sub-steps that are meaningless in isolation.

    Param shape:
        {"actions": [{"action": "click", "params": {...}}, ...]}

    Returns True only if ALL sub-actions succeed.
    """
    sub_actions = params.get("actions", [])
    if not sub_actions:
        logger.warning("[Act] batch: received empty actions list — skipping.")
        return True

    logger.info(f"[Act] batch: executing {len(sub_actions)} sub-actions sequentially.")
    for i, sub in enumerate(sub_actions):
        # Normalise: support both {"action": "X", "params": {...}} and {"action": "X", "x": ...}
        if "params" not in sub and "action" in sub:
            sub = {"action": sub["action"], "params": {k: v for k, v in sub.items() if k != "action"}}
        ok = execute(sub)
        if not ok:
            logger.error(f"[Act] batch: sub-action {i+1}/{len(sub_actions)} failed ({sub.get('action')}). Aborting batch.")
            return False
        # Small settle gap between sub-actions for UI responsiveness
        time.sleep(0.08)

    logger.success(f"[Act] batch: all {len(sub_actions)} sub-actions completed.")
    return True

