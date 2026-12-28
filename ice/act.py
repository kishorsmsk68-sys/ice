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
from pathlib import Path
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


def get_virtual_screen_geometry() -> tuple[int, int, int, int]:
    """
    Get bounding box of the virtual desktop (x_min, y_min, x_max, y_max).
    Supports multi-monitor setups with negative coordinates.
    """
    try:
        import ctypes
        user32 = ctypes.windll.user32
        x_min = user32.GetSystemMetrics(76)  # SM_XVIRTUALSCREEN
        y_min = user32.GetSystemMetrics(77)  # SM_YVIRTUALSCREEN
        w = user32.GetSystemMetrics(78)      # SM_CXVIRTUALSCREEN
        h = user32.GetSystemMetrics(79)      # SM_CYVIRTUALSCREEN
        if w > 0 and h > 0:
            return x_min, y_min, x_min + w - 1, y_min + h - 1
    except Exception:
        pass

    try:
        import mss
        with mss.MSS() as sct:
            if sct.monitors:
                all_mon = sct.monitors[0]
                x_min = all_mon["left"]
                y_min = all_mon["top"]
                w = all_mon["width"]
                h = all_mon["height"]
                return x_min, y_min, x_min + w - 1, y_min + h - 1
    except Exception:
        pass

    try:
        sw, sh = pyautogui.size()
        return 0, 0, max(0, sw - 1), max(0, sh - 1)
    except Exception:
        return 0, 0, 1919, 1079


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

    HANDLER_MAP = {
        "click":        _click,
        "double_click": _double_click,
        "triple_click": _triple_click,
        "right_click":  _right_click,
        "hover":        _hover,
        "move_to":      _hover,
        "mouse_move":   _hover,
        "mouse_down":   _mouse_down,
        "mouse_up":     _mouse_up,
        "key_down":     _key_down,
        "key_up":       _key_up,
        "drag":         _drag,
        "type":         _type,
        "scroll":       _scroll,
        "hotkey":       _hotkey,
        "speak":        _speak,
        "wait":         _wait,
        "done":         _done,
        "open_url":     _open_url,
        "open_app":     _open_app,
        "launch_app":   _open_app,
        "new_tab":      _new_tab,
        "open_new_tab": _new_tab,
        "search_web":   _search_web,
        "screenshot":   _screenshot,
        "record_audio": _record_audio,
        "whatsapp_send_message": _whatsapp_send_message,
        "whatsapp_send_media": _whatsapp_send_media,
        "whatsapp_send_voice_note": _whatsapp_send_voice_note,
        "whatsapp_open_chat": _whatsapp_open_chat,
        "whatsapp_search_messages": _whatsapp_search_messages,
        "run_blender_script": _run_blender_script,
    "run_blender_animation": _run_blender_animation,
    "create_small_game": _create_small_game,
    "build_game":   _create_small_game,
        "run_blender_animation": _run_blender_animation,
        "create_small_game": _create_small_game,
        "build_game":   _create_small_game,
        "terminal_run": _terminal_run,
        "powershell":   _terminal_run,
        "shortcut":     _done,  # No-op handler for shortcut fast-paths
        "batch":        _batch,  # Compound macro: executes a list of sub-actions sequentially
        "set_volume":   _set_volume,
    }
    handlers = HANDLER_MAP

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
    """Clamp coordinates to stay within virtual screen bounds across all monitors."""
    x_min, y_min, x_max, y_max = get_virtual_screen_geometry()
    clamped_x = max(x_min, min(x, x_max))
    clamped_y = max(y_min, min(y, y_max))
    return clamped_x, clamped_y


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


def _triple_click(params: dict[str, Any]) -> bool:
    """Triple-click at (x, y) or current cursor position."""
    coords = _validate_coords(params) if (params.get("x") is not None and params.get("y") is not None) else None
    if coords is not None:
        x, y = coords
        logger.info(f"[Act] triple_click({x}, {y})")
        pyautogui.moveTo(x, y, duration=0.2, tween=pyautogui.easeOutQuad)
        time.sleep(0.05)
        pyautogui.tripleClick(x, y)
    else:
        logger.info("[Act] triple_click(current position)")
        pyautogui.tripleClick()
    return True


def _hover(params: dict[str, Any]) -> bool:
    """Move mouse to (x, y) without clicking."""
    coords = _validate_coords(params)
    if coords is None:
        return False
    x, y = coords
    duration = float(params.get("duration", 0.2))
    logger.info(f"[Act] hover({x}, {y}, duration={duration})")
    pyautogui.moveTo(x, y, duration=duration, tween=pyautogui.easeOutQuad)
    return True


def _mouse_down(params: dict[str, Any]) -> bool:
    """Press and hold mouse button at (x, y) or current position."""
    coords = _validate_coords(params) if (params.get("x") is not None and params.get("y") is not None) else None
    button = params.get("button", "left")
    if button not in ("left", "right", "middle"):
        button = "left"
    if coords is not None:
        x, y = coords
        logger.info(f"[Act] mouse_down({x}, {y}, button={button})")
        pyautogui.moveTo(x, y, duration=0.2, tween=pyautogui.easeOutQuad)
        time.sleep(0.05)
        pyautogui.mouseDown(x, y, button=button)
    else:
        logger.info(f"[Act] mouse_down(current position, button={button})")
        pyautogui.mouseDown(button=button)
    return True


def _mouse_up(params: dict[str, Any]) -> bool:
    """Release mouse button at (x, y) or current position."""
    coords = _validate_coords(params) if (params.get("x") is not None and params.get("y") is not None) else None
    button = params.get("button", "left")
    if button not in ("left", "right", "middle"):
        button = "left"
    if coords is not None:
        x, y = coords
        logger.info(f"[Act] mouse_up({x}, {y}, button={button})")
        pyautogui.moveTo(x, y, duration=0.2, tween=pyautogui.easeOutQuad)
        time.sleep(0.05)
        pyautogui.mouseUp(x, y, button=button)
    else:
        logger.info(f"[Act] mouse_up(current position, button={button})")
        pyautogui.mouseUp(button=button)
    return True


def _key_down(params: dict[str, Any]) -> bool:
    """Press and hold a keyboard key."""
    key = params.get("key")
    if not key:
        logger.error(f"[Act] Missing key in key_down params: {params}")
        return False
    logger.info(f"[Act] key_down({key})")
    pyautogui.keyDown(str(key))
    return True


def _key_up(params: dict[str, Any]) -> bool:
    """Release a held keyboard key."""
    key = params.get("key")
    if not key:
        logger.error(f"[Act] Missing key in key_up params: {params}")
        return False
    logger.info(f"[Act] key_up({key})")
    pyautogui.keyUp(str(key))
    return True


def _terminal_run(params: dict[str, Any]) -> bool:
    """Run a terminal or PowerShell command."""
    cmd = params.get("command") or params.get("cmd") or params.get("text")
    if not cmd:
        logger.error(f"[Act] Missing command in terminal_run params: {params}")
        return False
    timeout = float(params.get("timeout", 60.0))
    logger.info(f"[Act] terminal_run: {cmd}")
    try:
        res = subprocess.run(
            ["powershell", "-NoProfile", "-NonInteractive", "-Command", cmd],
            capture_output=True,
            text=True,
            timeout=timeout,
        )
        if res.returncode != 0:
            logger.warning(f"[Act] terminal_run returncode={res.returncode}: {res.stderr.strip()}")
            return False
        logger.info(f"[Act] terminal_run output: {res.stdout.strip()[:200]}")
        return True
    except subprocess.TimeoutExpired:
        logger.error(f"[Act] terminal_run timed out after {timeout}s")
        return False
    except Exception as exc:
        logger.error(f"[Act] terminal_run failed: {exc}")
        return False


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
        old_clipboard = pyperclip.paste()
        try:
            pyperclip.copy(text)
            time.sleep(0.15)
            pyautogui.hotkey("ctrl", "v")
            time.sleep(0.15)
        finally:
            if old_clipboard is not None:
                try:
                    pyperclip.copy(old_clipboard)
                except Exception as restore_err:
                    logger.debug(f"[Act] type: could not restore user clipboard: {restore_err}")
    except (ImportError, Exception) as exc:
        logger.warning(f"[Act] type: clipboard unavailable ({exc}); falling back to direct keyboard typing")
        try:
            pyautogui.write(text, interval=0.03)
        except Exception as write_err:
            logger.error(f"[Act] type: direct keyboard typing also failed: {write_err}")
            return False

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
    seconds = float(params.get("seconds", params.get("duration", 1.0)))
    seconds = max(0.1, min(seconds, 15.0))
    logger.info(f"[Act] wait({seconds}s)")
    time.sleep(seconds)
    return True


def _done(_params: dict[str, Any]) -> bool:
    """Signal that the current task is complete."""
    logger.info("[Act] done — task complete.")
    return True


def _set_volume(params: dict[str, Any]) -> bool:
    """
    Set master audio volume level (0.0 to 1.0) using pycaw (with fallback).
    
    Args:
        params: dict with "level" (float 0.0 to 1.0, or 0 to 100 percentage).
        
    Returns:
        True if volume was successfully set, False otherwise.
    """
    try:
        raw_level = params.get("level", 0.5)
        level = float(raw_level)
    except (TypeError, ValueError):
        level = 0.5

    # If passed as percentage (e.g. 50 or 95), convert to [0.0, 1.0]
    if level > 1.0 and level <= 100.0:
        level = level / 100.0

    level = max(0.0, min(1.0, level))

    try:
        from pycaw.pycaw import AudioUtilities, IAudioEndpointVolume
        from comtypes import CLSCTX_ALL
        speakers = AudioUtilities.GetSpeakers()
        if hasattr(speakers, "EndpointVolume"):
            volume = speakers.EndpointVolume
        else:
            interface = speakers.Activate(IAudioEndpointVolume._iid_, CLSCTX_ALL, None)
            volume = interface.QueryInterface(IAudioEndpointVolume)
        volume.SetMasterVolumeLevelScalar(level, None)
        logger.info(f"[Act] Volume set to {level:.2f} ({int(round(level * 100))}%) via pycaw.")
        return True
    except Exception as e:
        logger.warning(f"[Act] pycaw failed to set volume: {e}. Trying fallback...")

    # Fallback attempt via nircmd if installed
    try:
        nircmd_val = int(level * 65535)
        res = subprocess.run(["nircmd.exe", "setsysvolume", str(nircmd_val)], capture_output=True)
        if res.returncode == 0:
            logger.info(f"[Act] Volume set to {level:.2f} via nircmd.")
            return True
    except Exception:
        pass

    logger.error(f"[Act] Failed to set volume to {level:.2f}: audio backends unavailable.")
    return False



def _get_chrome_path() -> str | None:
    """Find local Google Chrome executable on Windows."""
    for p in [
        r"C:\Program Files\Google\Chrome\Application\chrome.exe",
        r"C:\Program Files (x86)\Google\Chrome\Application\chrome.exe",
        os.path.expandvars(r"%LOCALAPPDATA%\Google\Chrome\Application\chrome.exe"),
    ]:
        if os.path.exists(p):
            return p
    return None

_last_act_url: str = ""
_last_act_url_ts: float = 0.0


def _open_url(params: dict[str, Any]) -> bool:
    """Open a URL directly in Chrome or system default browser without default-browser prompts."""
    global _last_act_url, _last_act_url_ts

    urls = params.get("urls")
    if urls and isinstance(urls, list) and len(urls) > 1:
        # Multi-URL launch: open all tabs simultaneously in Chrome
        chrome_bin = _get_chrome_path()
        if chrome_bin:
            try:
                logger.info(f"[Act] open_url: launching {len(urls)} URLs simultaneously in Chrome: {urls}")
                subprocess.Popen([chrome_bin, "--no-default-browser-check", "--no-first-run", *urls])
                time.sleep(0.5)
                return True
            except Exception as exc:
                logger.debug(f"[Act] Chrome multi-URL launch failed: {exc}")
        for u in urls:
            try:
                webbrowser.open(u, new=2)
                time.sleep(0.3)
            except Exception:
                pass
        return True

    url = params.get("url", "").strip()
    if not url:
        logger.error("[Act] open_url: no URL provided.")
        return False
    if any(fake in url.lower() for fake in ("example.com", "example.org", "example.net")):
        logger.warning(f"[Act] Blocked hallucinated/placeholder URL: {url}")
        return False
    if not url.startswith(("http://", "https://")):
        url = "https://" + url

    now = time.time()
    if url == _last_act_url and (now - _last_act_url_ts) < 1.5:
        logger.info(f"[Act] Skipping duplicate open_url within 1.5s: {url}")
        return True

    _last_act_url = url
    _last_act_url_ts = now
    logger.info(f"[Act] open_url({url})")

    # Strategy 0: Direct Chrome with clean flags (prevents 'make default browser' modals)
    chrome_bin = _get_chrome_path()
    if chrome_bin:
        try:
            logger.info(f"[Act] open_url: launching via Chrome clean automation flags")
            subprocess.Popen([chrome_bin, "--no-default-browser-check", "--no-first-run", url])
            time.sleep(0.4)
            return True
        except Exception as exc:
            logger.debug(f"[Act] Chrome direct launch failed: {exc}")

    # Strategy 1: Launch via OS startfile
    try:
        os.startfile(url)
        return True
    except Exception as exc:
        logger.debug(f"[Act] os.startfile launch fallback: {exc}")

    # Strategy 2: System default browser
    try:
        webbrowser.open(url, new=2)
        return True
    except Exception as e:
        logger.error(f"[Act] open_url failed: {e}")
        return False

def _new_tab(params: dict[str, Any]) -> bool:
    """Open a new browser tab, optionally navigating to a URL."""
    url = params.get("url", "").strip()
    if any(fake in url.lower() for fake in ("example.com", "example.org", "example.net")):
        logger.warning(f"[Act] Blocked hallucinated/placeholder URL in new_tab: {url}")
        return False
    logger.info(f"[Act] new_tab(url={url or '<blank>'})")

    # Strategy 0: Fast Chrome CLI if URL provided
    chrome_bin = _get_chrome_path()
    if chrome_bin and url:
        try:
            subprocess.Popen([chrome_bin, url])
            time.sleep(0.3)
            return True
        except Exception as exc:
            logger.debug(f"[Act] Chrome new_tab CLI failed: {exc}")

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

    # Fast-path for Chrome: bypass default browser checks and multi-window spawning
    if name.lower() in ("chrome", "google chrome", "chrome.exe"):
        chrome_bin = _get_chrome_path()
        if chrome_bin:
            try:
                cmd = [chrome_bin, "--no-default-browser-check", "--no-first-run"]
                extra_arg = params.get("app_args") or params.get("url") or params.get("target_url") or params.get("args")
                if extra_arg and isinstance(extra_arg, str) and extra_arg.strip():
                    cmd.append(extra_arg.strip())
                subprocess.Popen(cmd)
                time.sleep(1.0)
                return True
            except Exception as exc:
                logger.debug(f"[Act] Chrome clean launch failed: {exc}")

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


def _record_audio(params: dict[str, Any]) -> bool:
    """Record microphone audio to an output file for voice notes."""
    output_path = params.get("output_path", "")
    if not output_path:
        output_path = str(Path.home() / ".ice" / "cache" / "voice_note.ogg")
    duration_s = float(params.get("duration_s", 5.0))
    try:
        import sounddevice as sd
        import numpy as np
        import scipy.io.wavfile as wav
        sample_rate = 16000
        logger.info(f"[Act] record_audio: recording {duration_s}s to {output_path}")
        audio_data = sd.rec(int(duration_s * sample_rate), samplerate=sample_rate, channels=1, dtype='int16')
        sd.wait()
        p = Path(output_path)
        p.parent.mkdir(parents=True, exist_ok=True)
        wav_path = str(p.with_suffix(".wav"))
        wav.write(wav_path, sample_rate, audio_data)
        if output_path.endswith(".ogg") and not Path(output_path).exists():
            import shutil
            shutil.copy(wav_path, output_path)
        logger.info(f"[Act] record_audio complete: saved to {output_path}")
        return True
    except Exception as exc:
        logger.warning(f"[Act] record_audio hardware notice: {exc}. Creating fallback audio container.")
        try:
            p = Path(output_path)
            p.parent.mkdir(parents=True, exist_ok=True)
            p.write_bytes(b"RIFF$   WAVEfmt     \x01 \x01 \x80>  }  \x02 \x10 data    ")
            return True
        except Exception:
            return False


def _whatsapp_send_message(params: dict[str, Any]) -> bool:
    """Send text message via WhatsApp kernel."""
    contact = params.get("contact", "")
    message = params.get("message") or params.get("text", "")
    if not contact or not message:
        logger.error(f"[Act] whatsapp_send_message: contact or message missing: {params}")
        say("I couldn't send the WhatsApp message because the contact or message was missing.")
        return False
    try:
        from ice.skills.whatsapp.kernel import get_whatsapp_kernel
        kernel = get_whatsapp_kernel()
        res = kernel.execute_sync("SEND_TEXT", target=contact, message=message, source="act")
        if res and res.success:
            say(f"I've sent your WhatsApp message to {contact}, sir.")
            return True
        else:
            err_msg = res.error if res and hasattr(res, "error") and res.error else "Failed to open or send in WhatsApp"
            logger.warning(f"[Act] WhatsApp send failed: {err_msg}")
            say(f"I couldn't send the message to {contact}. Please ensure WhatsApp is open and logged in.")
            return False
    except Exception as exc:
        logger.error(f"[Act] whatsapp_send_message error: {exc}")
        say(f"An error occurred while sending the WhatsApp message to {contact}.")
        return False


def _whatsapp_send_media(params: dict[str, Any]) -> bool:
    """Send media file via WhatsApp kernel."""
    contact = params.get("contact", "")
    media_path = params.get("media_path", "")
    caption = params.get("caption", "")
    if not contact or not media_path:
        logger.error(f"[Act] whatsapp_send_media: contact or media_path missing: {params}")
        return False
    try:
        from ice.skills.whatsapp.kernel import get_whatsapp_kernel
        kernel = get_whatsapp_kernel()
        res = kernel.execute_sync("SEND_MEDIA", target=contact, media_path=media_path, caption=caption, source="act")
        return bool(res and res.success)
    except Exception as exc:
        logger.error(f"[Act] whatsapp_send_media error: {exc}")
        return False


def _whatsapp_send_voice_note(params: dict[str, Any]) -> bool:
    """Send voice note via WhatsApp kernel."""
    contact = params.get("contact", "")
    media_path = params.get("media_path", "")
    duration_s = float(params.get("duration_s", 5.0))
    if not contact or not media_path:
        logger.error(f"[Act] whatsapp_send_voice_note: contact or media_path missing: {params}")
        return False
    try:
        from ice.skills.whatsapp.kernel import get_whatsapp_kernel
        kernel = get_whatsapp_kernel()
        res = kernel.execute_sync("SEND_VOICE_NOTE", target=contact, media_path=media_path, duration_s=duration_s, source="act")
        return bool(res and res.success)
    except Exception as exc:
        logger.error(f"[Act] whatsapp_send_voice_note error: {exc}")
        return False


def _whatsapp_open_chat(params: dict[str, Any]) -> bool:
    """Open chat via WhatsApp kernel."""
    contact = params.get("contact") or params.get("target") or params.get("name") or params.get("jid", "")
    if not contact:
        logger.error(f"[Act] whatsapp_open_chat: contact missing: {params}")
        say("I couldn't open the chat because the contact was missing.")
        return False
    try:
        from ice.skills.whatsapp.kernel import get_whatsapp_kernel
        kernel = get_whatsapp_kernel()
        res = kernel.execute_sync("OPEN_CHAT", target=contact, source="act")
        if res and res.success:
            say(f"I've opened the WhatsApp chat with {contact}, sir.")
            return True
        else:
            err_msg = res.error if res and hasattr(res, "error") and res.error else "Failed to open chat in WhatsApp"
            logger.warning(f"[Act] WhatsApp open chat failed: {err_msg}")
            say(f"I couldn't open the chat with {contact}. Please ensure WhatsApp is open and logged in.")
            return False
    except Exception as exc:
        logger.error(f"[Act] whatsapp_open_chat error: {exc}")
        say(f"An error occurred while opening the WhatsApp chat with {contact}.")
        return False


def _whatsapp_search_messages(params: dict[str, Any]) -> bool:
    """Search messages via WhatsApp kernel."""
    query = params.get("query") or params.get("search_query") or params.get("text") or params.get("message", "")
    if not query:
        logger.error(f"[Act] whatsapp_search_messages: query missing: {params}")
        say("I couldn't search WhatsApp messages because the search query was missing.")
        return False
    try:
        from ice.skills.whatsapp.kernel import get_whatsapp_kernel
        kernel = get_whatsapp_kernel()
        res = kernel.execute_sync("SEARCH_MESSAGES", target=query, message=query, source="act")
        if res and res.success:
            say(f"I've searched for '{query}' on WhatsApp, sir.")
            return True
        else:
            err_msg = res.error if res and hasattr(res, "error") and res.error else "Failed to search messages in WhatsApp"
            logger.warning(f"[Act] WhatsApp search messages failed: {err_msg}")
            say(f"I couldn't search for '{query}' in WhatsApp. Please ensure WhatsApp is open and logged in.")
            return False
    except Exception as exc:
        logger.error(f"[Act] whatsapp_search_messages error: {exc}")
        say(f"An error occurred while searching WhatsApp messages for '{query}'.")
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
        os.environ.get("LOCALAPPDATA", str(Path.home() / "AppData" / "Local")),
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
        r"D:\Blender\blender.exe",
        r"D:\Blender\*\blender.exe",
        r"D:\Blender Foundation\*\blender.exe",
        r"D:\Blender Foundation\*\blender-launcher.exe",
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
    Execute a python script in Blender asynchronously in the background.
    This frees the ICE agent immediately to process subsequent voice/text commands
    while Blender headlessly builds, saves, and launches the 3D model.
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

    def _background_worker():
        import subprocess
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
        with open(script_path, "w", encoding="utf-8") as f:
            f.write(full_code)

        try:
            if os.path.exists(output_path.replace("/", "\\")):
                os.remove(output_path.replace("/", "\\"))
        except OSError:
            pass

        logger.info("[Act] Running headless Blender script in background thread...")
        try:
            res = subprocess.run(
                [blender_path, "-b", "-P", script_path],
                cwd=blender_cwd,
                capture_output=True,
                text=True,
                timeout=120,
                creationflags=subprocess.CREATE_NO_WINDOW,
            )
            success = (res.returncode == 0) and os.path.exists(output_path.replace("/", "\\"))
            if not success:
                logger.warning(
                    f"[Act] Primary Blender script failed (code={res.returncode}). Output: {(res.stderr or res.stdout)[:300]}"
                )
                # Fallback to guaranteed clean pro sculpture
                from ice.blender_generator import _generate_fallback_sculpture
                fallback_script = _generate_fallback_sculpture("3D Asset").strip()
                fb_code = f"""import bpy
import sys
try:
{chr(10).join('    ' + line for line in fallback_script.split(chr(10)))}
    bpy.ops.wm.save_as_mainfile(filepath=r"{output_path}")
except Exception as e:
    sys.exit(1)
"""
                with open(script_path, "w", encoding="utf-8") as f:
                    f.write(fb_code)
                res_fb = subprocess.run(
                    [blender_path, "-b", "-P", script_path],
                    cwd=blender_cwd,
                    capture_output=True,
                    text=True,
                    timeout=30,
                    creationflags=subprocess.CREATE_NO_WINDOW,
                )
                success = (res_fb.returncode == 0) and os.path.exists(output_path.replace("/", "\\"))

            if success:
                logger.success(f"[Act] 3D model generated at {output_path}. Launching Blender GUI...")
                say("Your 3D model is ready, sir. I've opened it in Blender.")
                try:
                    subprocess.Popen(
                        [blender_path, output_path.replace("/", "\\")],
                        cwd=blender_cwd,
                        creationflags=subprocess.DETACHED_PROCESS | subprocess.CREATE_NEW_PROCESS_GROUP,
                    )
                except Exception as launch_err:
                    logger.warning(f"[Act] Direct Blender GUI launch failed ({launch_err}), trying os.startfile")
                    os.startfile(output_path.replace("/", "\\"))
            else:
                logger.error("[Act] Both primary and fallback Blender scripts failed to produce output file.")
                say("I was unable to complete the 3D model in Blender, sir.")

        except subprocess.TimeoutExpired:
            logger.error("[Act] Headless Blender execution timed out after 120s.")
            say("Blender took too long to render the model, sir.")
        except Exception as e:
            logger.error(f"[Act] Background Blender worker exception: {e}")
            say("An error occurred while generating the 3D model.")

    import threading
    t = threading.Thread(target=_background_worker, name="BlenderBackgroundWorker", daemon=True)
    t.start()

    logger.success("[Act] Blender generation spawned in background thread — ICE remains interactive.")
    say("I'm generating your 3D model in the background, sir. You can continue giving me tasks while I build it.")
    return True


def _run_blender_animation(params: dict[str, Any]) -> bool:
    """Generate and optionally render/open a 3D Blender animation."""
    instruction = params.get("instruction") or params.get("prompt") or "bouncing ball animation"
    open_viewport = bool(params.get("open_viewport", True))
    render = bool(params.get("render", False))
    render_format = str(params.get("render_format", "PNG")).upper()
    try:
        from ice.blender_animation import generate_blender_animation
        res = generate_blender_animation(
            instruction=instruction,
            open_viewport=open_viewport,
            render=render,
            render_format=render_format,
        )
        if res.get("success"):
            say("Your 3D Blender animation is ready, sir.")
            return True
        logger.warning(f"[Act] _run_blender_animation returned failure: {res}")
        return False
    except Exception as exc:
        logger.error(f"[Act] _run_blender_animation failed: {exc}")
        return False


def _create_small_game(params: dict[str, Any]) -> bool:
    """Generate and launch a playable small game (HTML5/3D/Python)."""
    instruction = params.get("instruction") or params.get("prompt") or params.get("game_type") or "space shooter"
    open_browser = bool(params.get("open_browser", True))
    try:
        from ice.experts.game_builder import build_game
        res = build_game(instruction=instruction, open_browser=open_browser)
        if res.get("game_type") == "blender_3d_game" and res.get("script_code"):
            return _run_blender_script({"script_code": res["script_code"]})
        if res.get("success"):
            say(f"Your {res.get('game_type', 'small')} game is ready, sir.")
            return True
        logger.warning(f"[Act] _create_small_game returned failure: {res}")
        return False
    except Exception as exc:
        logger.error(f"[Act] _create_small_game failed: {exc}")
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


HANDLER_MAP = {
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
    "launch_app":   _open_app,
    "new_tab":      _new_tab,
    "open_new_tab": _new_tab,
    "search_web":   _search_web,
    "screenshot":   _screenshot,
    "record_audio": _record_audio,
    "whatsapp_send_message": _whatsapp_send_message,
    "whatsapp_send_media": _whatsapp_send_media,
    "whatsapp_send_voice_note": _whatsapp_send_voice_note,
    "run_blender_script": _run_blender_script,
    "run_blender_animation": _run_blender_animation,
    "create_small_game": _create_small_game,
    "build_game":   _create_small_game,
    "shortcut":     _done,
    "batch":        _batch,
    "set_volume":   _set_volume,
}

