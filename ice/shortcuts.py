"""
ice/shortcuts.py
────────────────
Keyboard Shortcut First Strategy for Ice AI.

For common OS-level tasks, this module provides instant keyboard shortcuts
that bypass the entire vision/click pipeline — 100% reliable and instant.

Uses Win32 API directly for Windows key combos (pyautogui is unreliable
for Win+key combinations on Windows).
"""

from __future__ import annotations

import ctypes
import ctypes.wintypes
import re
import time
import os
from loguru import logger

# Windows virtual key codes
VK_LWIN   = 0x5B
VK_DOWN   = 0x28
VK_LEFT   = 0x25
VK_UP     = 0x26
VK_F4     = 0x73
VK_F5     = 0x74
VK_F11    = 0x7A
VK_TAB    = 0x09
VK_LALT   = 0xA4
VK_LCTRL  = 0xA2
VK_LSHIFT = 0xA0
VK_W      = 0x57
VK_T      = 0x54
VK_R      = 0x52
VK_E      = 0x45
VK_I      = 0x49
VK_L      = 0x4C
VK_D      = 0x44
VK_S      = 0x53
VK_A      = 0x41
VK_C      = 0x43
VK_V      = 0x56
VK_X      = 0x58
VK_Z      = 0x5A
VK_Y      = 0x59
VK_P      = 0x50
VK_F      = 0x46
VK_EQUAL  = 0xBB
VK_MINUS  = 0xBD
VK_0      = 0x30
VK_ESCAPE = 0x1B
VK_N      = 0x4E

KEYEVENTF_KEYUP = 0x0002


def _send_key(vk: int, up: bool = False) -> None:
    """Send a single key event via Win32 SendInput."""
    INPUT_KEYBOARD = 1
    class KEYBDINPUT(ctypes.Structure):
        _fields_ = [
            ("wVk",         ctypes.c_ushort),
            ("wScan",       ctypes.c_ushort),
            ("dwFlags",     ctypes.c_ulong),
            ("time",        ctypes.c_ulong),
            ("dwExtraInfo", ctypes.POINTER(ctypes.c_ulong)),
        ]

    class INPUT(ctypes.Structure):
        class _INPUT(ctypes.Union):
            _fields_ = [("ki", KEYBDINPUT)]
        _anonymous_ = ("_input",)
        _fields_ = [("type", ctypes.c_ulong), ("_input", _INPUT)]

    flags = KEYEVENTF_KEYUP if up else 0
    extra = ctypes.c_ulong(0)
    inp = INPUT(
        type=INPUT_KEYBOARD,
        ki=KEYBDINPUT(wVk=vk, wScan=0, dwFlags=flags, time=0,
                      dwExtraInfo=ctypes.pointer(extra)),
    )
    ctypes.windll.user32.SendInput(1, ctypes.byref(inp), ctypes.sizeof(inp))


def _combo(*vks: int, delay: float = 0.05) -> None:
    """Press a combination of keys and release them in reverse order."""
    for vk in vks:
        _send_key(vk, up=False)
        time.sleep(delay)
    for vk in reversed(vks):
        _send_key(vk, up=True)
        time.sleep(delay)


def _minimize_active_window() -> bool:
    """Minimize the currently focused window using Win32 directly."""
    try:
        user32 = ctypes.windll.user32
        hwnd = user32.GetForegroundWindow()
        if hwnd:
            SW_MINIMIZE = 6
            user32.ShowWindow(hwnd, SW_MINIMIZE)
            return True
    except Exception as e:
        logger.warning(f"[Shortcuts] Win32 minimize failed: {e}")
    return False


def _maximize_active_window() -> bool:
    """Maximize the currently focused window using Win32 directly."""
    try:
        user32 = ctypes.windll.user32
        hwnd = user32.GetForegroundWindow()
        if hwnd:
            SW_MAXIMIZE = 3
            user32.ShowWindow(hwnd, SW_MAXIMIZE)
            return True
    except Exception as e:
        logger.warning(f"[Shortcuts] Win32 maximize failed: {e}")
    return False
def _find_browser_hwnd() -> int | None:
    """Find the foreground Edge or Chrome window handle."""
    import ctypes
    user32 = ctypes.windll.user32
    
    # Get the current foreground window
    hwnd = user32.GetForegroundWindow()
    if hwnd:
        # Check if it's a browser (class name check)
        buf = ctypes.create_unicode_buffer(256)
        user32.GetClassNameW(hwnd, buf, 256)
        cls = buf.value
        if cls in ("Chrome_WidgetWin_1", "MozillaWindowClass"):
            return hwnd

    # Otherwise enumerate windows to find Edge/Chrome
    found = [None]
    EnumWindowsProc = ctypes.WINFUNCTYPE(ctypes.c_bool, ctypes.c_int, ctypes.c_int)

    def callback(h, _):
        if not user32.IsWindowVisible(h):
            return True
        buf = ctypes.create_unicode_buffer(256)
        user32.GetClassNameW(h, buf, 256)
        if buf.value in ("Chrome_WidgetWin_1", "MozillaWindowClass"):
            found[0] = h
            return False  # stop enumeration
        return True

    user32.EnumWindows(EnumWindowsProc(callback), 0)
    return found[0]


def _close_other_tabs(match) -> bool:
    """
    Close all browser tabs EXCEPT the one whose title contains the keyword.
    Uses pure keyboard shortcuts (Ctrl+W, Ctrl+Tab) to bypass UI differences
    like Edge Vertical Tabs vs Horizontal Tabs.
    """
    import pyautogui
    import ctypes
    import ctypes.wintypes
    import time

    try:
        user32 = ctypes.windll.user32

        # Step 1: Find and activate the browser
        hwnd = _find_browser_hwnd()
        if not hwnd:
            logger.warning("[Shortcuts] No browser window found — trying foreground window")
            hwnd = user32.GetForegroundWindow()

        user32.ShowWindow(hwnd, 9)   # SW_RESTORE
        user32.SetForegroundWindow(hwnd)
        time.sleep(0.4)
        
        # Extract the keyword if the user said "except X" or "keep X"
        keep_keyword = ""
        if hasattr(match, "group") and match.lastindex and match.lastindex >= 3:
            keep_keyword = match.group(3)
            
        kw = keep_keyword.lower().strip() if keep_keyword else ""
        buf = ctypes.create_unicode_buffer(512)
        
        # If no keyword provided, keep the initially active tab
        if not kw:
            user32.GetWindowTextW(hwnd, buf, 512)
            kw = buf.value.lower()
            logger.info(f"[Shortcuts] No keep_keyword provided, keeping current tab: '{kw}'")

        seen_titles = set()
        consecutive_kept = 0
        
        logger.info(f"[Shortcuts] Closing all tabs except those matching '{kw}'")

        # Step 2: Loop through tabs
        for _ in range(50):   # max 50 iterations to prevent infinite loop
            user32.GetWindowTextW(hwnd, buf, 512)
            title = buf.value.lower()
            
            # If we've seen this exact title before AND we haven't just closed a tab
            # it means we've completed a full circle of all remaining kept tabs.
            if title in seen_titles and consecutive_kept >= len(seen_titles):
                break
                
            if kw in title:
                # Keep this tab, move to next
                seen_titles.add(title)
                consecutive_kept += 1
                pyautogui.hotkey('ctrl', 'tab')
                time.sleep(0.2)
            else:
                # Close this tab (focus automatically shifts to next tab)
                pyautogui.hotkey('ctrl', 'w')
                consecutive_kept = 0
                time.sleep(0.2)

        logger.info("[Shortcuts] ✓ 'Close other tabs' executed successfully")
        return True

    except Exception as e:
        logger.error(f"[Shortcuts] _close_other_tabs failed: {e}")
        return False






def _open_browser() -> bool:
    """Open the default web browser."""
    import webbrowser
    try:
        webbrowser.open("about:blank")
        time.sleep(1.0)
        return True
    except Exception as e:
        logger.error(f"[Shortcuts] _open_browser failed: {e}")
        return False


def _open_browser_new_tab() -> bool:
    """Open a new tab in the currently active browser window."""
    try:
        _combo(VK_LCTRL, VK_T)
        time.sleep(0.5)
        return True
    except Exception as e:
        logger.error(f"[Shortcuts] _open_browser_new_tab failed: {e}")
        return False


# ── URL deduplication guard (prevents double-open) ───────────────────────────
_last_opened_url: str = ""
_last_opened_ts: float = 0.0
_URL_DEDUP_WINDOW_S: float = 1.5


def _open_url_in_browser(url: str) -> bool:
    """Open a specific URL in the default browser reliably.
    
    Uses OS startfile first for guaranteed foreground activation on Windows 11,
    with a 1.5s dedup guard to prevent rapid multi-triggering.
    """
    import webbrowser
    global _last_opened_url, _last_opened_ts

    if not url.startswith(("http://", "https://")):
        url = "https://" + url

    now = time.time()
    if url == _last_opened_url and (now - _last_opened_ts) < _URL_DEDUP_WINDOW_S:
        logger.info(f"[Shortcuts] ⏭️ Skipping rapid duplicate open within 1.5s: {url}")
        return True

    _last_opened_url = url
    _last_opened_ts = now

    logger.info(f"[Shortcuts] 🌐 Opening URL: {url}")
    try:
        os.startfile(url)
        return True
    except Exception:
        pass

    try:
        webbrowser.open(url, new=2)
        return True
    except Exception as e:
        logger.error(f"[Shortcuts] _open_url_in_browser({url}) failed: {e}")
        return False


def _open_specific_app(match: re.Match) -> bool:
    """Open a specific application instantly and guarantee it takes foreground focus."""
    import ctypes, time, os
    app_name = match.group(1).lower()
    exe_map = {
        "chrome": "chrome.exe",
        "edge": "msedge.exe",
        "firefox": "firefox.exe",
        "notepad": "notepad.exe",
        "calculator": "calc.exe",
        "word": "winword.exe",
        "excel": "excel.exe",
        "whatsapp": "whatsapp:",
        "spotify": "spotify:"
    }
    exe = exe_map.get(app_name)
    if not exe:
        return False
    try:
        os.startfile(exe)
        
        user32 = ctypes.windll.user32
        EnumWindowsProc = ctypes.WINFUNCTYPE(ctypes.c_bool, ctypes.c_int, ctypes.c_int)
        
        for _ in range(25):
            time.sleep(0.2)
            found = False
            
            def callback(hwnd, extra):
                nonlocal found
                length = user32.GetWindowTextLengthW(hwnd)
                if length > 0:
                    buf = ctypes.create_unicode_buffer(length + 1)
                    user32.GetWindowTextW(hwnd, buf, length + 1)
                    title = buf.value.lower()
                    if app_name in title:
                        user32.ShowWindow(hwnd, 9)
                        user32.SetForegroundWindow(hwnd)
                        found = True
                        return False
                return True
                
            user32.EnumWindows(EnumWindowsProc(callback), 0)
            if found:
                time.sleep(0.5)
                return True

        logger.warning(f"[Shortcuts] App launched but failed to detect foreground window for '{app_name}'")
        return True
    except Exception as e:
        logger.error(f"[Shortcuts] Failed to open {exe}: {e}")
        return False


def _open_file_explorer() -> bool:
    """Launch Explorer directly instead of typing into an arbitrary window."""
    import subprocess
    try:
        subprocess.Popen(["explorer.exe"], close_fds=True)
        time.sleep(1.5)
        return True
    except Exception as exc:
        logger.error(f"[Shortcuts] Failed to open File Explorer: {exc}")
        return False


def _close_specific_app(match: re.Match) -> bool:
    """Close a specific application instantly via Taskkill."""
    app_name = match.group(1).lower()
    exe_map = {
        "chrome": "chrome.exe",
        "edge": "msedge.exe",
        "firefox": "firefox.exe",
        "notepad": "notepad.exe",
        "whatsapp": "WhatsApp.exe",
        "spotify": "Spotify.exe"
    }
    exe = exe_map.get(app_name)
    if not exe:
        return False
    try:
        import os, time
        os.system(f"taskkill /IM {exe} /F >nul 2>&1")
        time.sleep(0.5)
        return True
    except Exception as e:
        logger.error(f"[Shortcuts] Failed to close {exe}: {e}")
        return False


def _take_full_screenshot() -> bool:
    """Capture full screen instantly, save to Pictures/Screenshots and copy CF_DIB to clipboard."""
    try:
        import datetime
        from pathlib import Path
        import io
        from ice.capture import grab
        import win32clipboard
        
        img = grab()
        pictures_dir = Path.home() / "Pictures" / "Screenshots"
        pictures_dir.mkdir(parents=True, exist_ok=True)
        timestamp = datetime.datetime.now().strftime("%Y-%m-%d_%H-%M-%S")
        file_path = pictures_dir / f"Screenshot_{timestamp}.png"
        img.save(str(file_path))
        
        # Also cache to .ice/cache/current_screen.png
        cache_file = Path.home() / ".ice" / "cache" / "current_screen.png"
        cache_file.parent.mkdir(parents=True, exist_ok=True)
        img.save(str(cache_file))
        
        # Copy to clipboard as CF_DIB
        output = io.BytesIO()
        img.convert("RGB").save(output, "BMP")
        data = output.getvalue()[14:]
        output.close()
        
        win32clipboard.OpenClipboard()
        win32clipboard.EmptyClipboard()
        win32clipboard.SetClipboardData(win32clipboard.CF_DIB, data)
        win32clipboard.CloseClipboard()
        
        logger.success(f"[Shortcuts] ✓ Screenshot captured and saved to: {file_path}")
        return True
    except Exception as e:
        logger.error(f"[Shortcuts] _take_full_screenshot failed: {e}")
        return False


def _describe_screen() -> bool:
    """Capture current screen, analyze via Vision model, and speak back the description."""
    try:
        from ice.capture import grab
        from ice.reason import _call_vision
        from ice.speak import say
        from ice.ui_server import get_ui
        
        logger.info("[Shortcuts] 👁️ Capturing screen for description...")
        img = grab()
        prompt = (
            "You are a refined personal butler. Describe in 2-3 concise, natural sentences "
            "what is currently visible on the screen. Focus on the main active window, document, or webpage."
        )
        desc = _call_vision(img, prompt)
        if desc:
            logger.info(f"[Shortcuts] Vision description: {desc}")
            get_ui().emit("thought", desc)
            say(desc)
            return True
        return False
    except Exception as e:
        logger.error(f"[Shortcuts] _describe_screen failed: {e}")
        return False


# ── Shortcut map: pattern → (action_fn, description) ────────────────────────
# Each entry maps a regex to a callable that performs the action.

_SHORTCUT_MAP: list[tuple[str, callable, str]] = [
    # Window management — use Win32 directly (pyautogui Win+key is unreliable)
    (r"\bminimize\s+(all|the\s+screen)\b|\bshow\s+desktop\b", 
     lambda: os.system('powershell -command "(New-Object -ComObject Shell.Application).MinimizeAll()"'), 
     "Show desktop (COM Object)"),
    (r"^minimize$",                      _minimize_active_window,                     "Minimize window"),
    (r"^maximize$",                      _maximize_active_window,                     "Maximize window"),
    (r"^close\s*(window|app)?$",         lambda: _combo(VK_LALT, VK_F4),              "Close window (Alt+F4)"),
    (r"^close\s+tab$",                   lambda: _combo(VK_LCTRL, VK_W),              "Close tab (Ctrl+W)"),
    (r"^new\s+tab$",                     lambda: _combo(VK_LCTRL, VK_T),              "New tab (Ctrl+T)"),
    (r"^reopen\s+tab$",                  lambda: _combo(VK_LCTRL, VK_LSHIFT, VK_T),  "Reopen tab"),
    (r"^full\s*screen$",                 lambda: _combo(VK_F11),                      "Fullscreen (F11)"),
    (r"^lock\s*(screen|pc|computer)?$",  lambda: _combo(VK_LWIN, VK_L),              "Lock screen"),

    # Navigation
      (r"^go\s+back$",                     lambda: _combo(VK_LALT, VK_LEFT),           "Browser back (Alt+Left)"),
    (r"^(refresh|reload)$",              lambda: _combo(VK_F5),                       "Refresh (F5)"),
    (r"^hard\s+refresh$",                lambda: _combo(VK_LCTRL, VK_LSHIFT, VK_R),  "Hard refresh"),

    # Clipboard / Edit
    (r"^select\s+all$",                  lambda: _combo(VK_LCTRL, VK_A),              "Select all"),
    (r"^copy$",                          lambda: _combo(VK_LCTRL, VK_C),              "Copy"),
    (r"^paste$",                         lambda: _combo(VK_LCTRL, VK_V),              "Paste"),
    (r"^cut$",                           lambda: _combo(VK_LCTRL, VK_X),              "Cut"),
    (r"^undo$",                          lambda: _combo(VK_LCTRL, VK_Z),              "Undo"),
    (r"^redo$",                          lambda: _combo(VK_LCTRL, VK_Y),              "Redo"),
    (r"^save\s+as$",                     lambda: _combo(VK_LCTRL, VK_LSHIFT, VK_S),  "Save as"),
    (r"^save$",                          lambda: _combo(VK_LCTRL, VK_S),              "Save"),
    (r"^print$",                         lambda: _combo(VK_LCTRL, VK_P),              "Print"),
    (r"^(find|search\s+in\s+page)$",     lambda: _combo(VK_LCTRL, VK_F),              "Find in page"),

    # System tools
    (r"^task\s+manager$",                lambda: _combo(VK_LCTRL, VK_LSHIFT, VK_ESCAPE), "Task Manager"),
    (r"^settings$",                      lambda: _combo(VK_LWIN, VK_I),               "Settings"),
    (r"^file\s+explorer$",               lambda: _combo(VK_LWIN, VK_E),               "File Explorer"),
    (r"^run\s+(command|dialog)$",        lambda: _combo(VK_LWIN, VK_R),               "Run dialog"),
    (r"^(?:take\s+(?:a\s+)?screenshot|screen\s*shot|capture\s+(?:the\s+)?screen)(?:\s+.+)?$", _take_full_screenshot, "Capture Fullscreen Screenshot"),

    # Zoom
    (r"^zoom\s+in$",                     lambda: _combo(VK_LCTRL, VK_EQUAL),          "Zoom in"),
    (r"^zoom\s+out$",                    lambda: _combo(VK_LCTRL, VK_MINUS),          "Zoom out"),
    (r"^reset\s+zoom$",                  lambda: _combo(VK_LCTRL, VK_0),              "Reset zoom"),

    # ── Seamless Browser Automation (Fast-Paths) ──
    # These bypass the AI vision loop for instant, 100% reliable execution.
    (r"(close|remove|keep).{0,30}(all.{0,10}tab|other.{0,10}tab|tab.{0,10}except)\s*(.*)?",
     _close_other_tabs,                  "Close all other tabs"),

    (r"^open\s+(chrome|edge|firefox|notepad|calculator|word|excel|whatsapp|spotify)$",
     _open_specific_app,                 "Open specific application (OS Fast-Path)"),

    (r"^open\s+(?:the\s+)?(?:file\s+explorer|fileexplorer|file\s+manager)$",
     _open_file_explorer,                 "Open File Explorer"),

    (r"^open\s+gmail$",
     lambda: _open_url_in_browser("https://mail.google.com"), "Open Gmail"),
     
    (r"^close\s+(chrome|edge|firefox|notepad|whatsapp|spotify)$",
     _close_specific_app,                "Close specific application (OS Fast-Path)"),

    (r"^close\s+browser$",
     lambda: _combo(VK_LALT, VK_F4),      "Close browser window"),

    (r"^open\s+new\s+tab$",
     lambda: _combo(VK_LCTRL, VK_T),      "Open new browser tab"),

    (r"open.{0,20}(new tab|tab).{0,20}(chrome|edge|browser)",
     lambda: _open_browser_new_tab(),    "Open new tab in browser"),
     
    (r"^open\s+(?:the\s+)?(?:youtube|you tube|u tube|u2)$",
     lambda: _open_url_in_browser("https://www.youtube.com"), "Open YouTube"),

    (r"(?:what\s+(?:do\s+you\s+see|is\s+on\s+(?:the|my)\s+screen)|describe\s+(?:the\s+)?screen|read\s+(?:the\s+)?screen)",
     _describe_screen, "Describe Screen (Vision Fast-Path)"),
]

# Explicit risk level for every entry in _SHORTCUT_MAP (keyed by description).
# Gate uses the matched shortcut's explicit risk, never keyword scanning on raw text.
from ice.kernel.models import RiskTier as _RiskTier

SHORTCUT_RISK_MAP: dict[str, _RiskTier] = {
    "Show desktop (COM Object)": _RiskTier.SAFE,
    "Minimize window": _RiskTier.SAFE,
    "Maximize window": _RiskTier.SAFE,
    "Close window (Alt+F4)": _RiskTier.DESTRUCTIVE,
    "Close tab (Ctrl+W)": _RiskTier.DESTRUCTIVE,
    "New tab (Ctrl+T)": _RiskTier.REVERSIBLE,
    "Reopen tab": _RiskTier.REVERSIBLE,
    "Fullscreen (F11)": _RiskTier.SAFE,
    "Lock screen": _RiskTier.REVERSIBLE,
    "Browser back (Alt+Left)": _RiskTier.REVERSIBLE,
    "Refresh (F5)": _RiskTier.REVERSIBLE,
    "Hard refresh": _RiskTier.REVERSIBLE,
    "Select all": _RiskTier.REVERSIBLE,
    "Copy": _RiskTier.REVERSIBLE,
    "Paste": _RiskTier.REVERSIBLE,
    "Cut": _RiskTier.REVERSIBLE,
    "Undo": _RiskTier.REVERSIBLE,
    "Redo": _RiskTier.REVERSIBLE,
    "Save as": _RiskTier.REVERSIBLE,
    "Save": _RiskTier.REVERSIBLE,
    "Print": _RiskTier.REVERSIBLE,
    "Find in page": _RiskTier.SAFE,
    "Task Manager": _RiskTier.REVERSIBLE,
    "Settings": _RiskTier.REVERSIBLE,
    "File Explorer": _RiskTier.REVERSIBLE,
    "Run dialog": _RiskTier.REVERSIBLE,
    "Capture Fullscreen Screenshot": _RiskTier.SAFE,
    "Zoom in": _RiskTier.SAFE,
    "Zoom out": _RiskTier.SAFE,
    "Reset zoom": _RiskTier.SAFE,
    "Close all other tabs": _RiskTier.DESTRUCTIVE,
    "Open specific application (OS Fast-Path)": _RiskTier.REVERSIBLE,
    "Open File Explorer": _RiskTier.REVERSIBLE,
    "Open Gmail": _RiskTier.REVERSIBLE,
    "Close specific application (OS Fast-Path)": _RiskTier.DESTRUCTIVE,
    "Close browser window": _RiskTier.DESTRUCTIVE,
    "Open new browser tab": _RiskTier.REVERSIBLE,
    "Open new tab in browser": _RiskTier.REVERSIBLE,
    "Open YouTube": _RiskTier.REVERSIBLE,
    "Describe Screen (Vision Fast-Path)": _RiskTier.SAFE,
}


def match_shortcut(command: str) -> tuple[str, _RiskTier] | None:
    """Return (description, explicit_risk) for the first matching shortcut without executing it."""
    import re
    lower = (command or "").lower().strip()
    for pattern, _action_fn, description in _SHORTCUT_MAP:
        if re.search(pattern, lower):
            return description, SHORTCUT_RISK_MAP.get(description, _RiskTier.REVERSIBLE)
    return None


_shortcut_session = None
_shortcut_vocab = None
_shortcut_load_attempted = False

def _load_shortcut_model():
    global _shortcut_session, _shortcut_vocab, _shortcut_load_attempted
    if _shortcut_session is not None or _shortcut_load_attempted:
        return
    _shortcut_load_attempted = True
    import json
    import onnxruntime as ort
    from ice.config import cfg
    vocab_path = cfg.models_dir / "shortcut_vocab.json"
    model_path = cfg.models_dir / "shortcut_matcher.onnx"
    if not vocab_path.exists() or not model_path.exists():
        return
    try:
        with open(vocab_path, "r") as f:
            _shortcut_vocab = json.load(f)
        _shortcut_session = ort.InferenceSession(str(model_path), providers=['CPUExecutionProvider'])
    except Exception as e:
        # The regex fast-paths remain fully functional when an optional model
        # or its ONNX external-data sidecar is unavailable. Do not retry this
        # broken optional model for every task.
        logger.warning(f"[Shortcuts] Optional ONNX model disabled: {e}")

def _get_ngrams(text):
    text = " " + text.lower() + " "
    return [text[i:i+3] for i in range(len(text)-2)]

def _try_onnx_shortcut(command: str) -> bool:
    explicit_intent_words = {
        "open", "close", "launch", "start", "file", "explorer", "folder",
        "window", "active", "browser", "tab", "calculator", "notepad",
        "youtube", "chrome", "edge", "firefox", "whatsapp",
    }
    if explicit_intent_words.intersection(set(command.lower().split())):
        return False
    _load_shortcut_model()
    if not _shortcut_session or not _shortcut_vocab:
        return False
        
    import numpy as np
    vec = np.zeros(len(_shortcut_vocab), dtype=np.float32)
    ngrams = _get_ngrams(command)
    for ng in ngrams:
        if ng in _shortcut_vocab:
            vec[_shortcut_vocab[ng]] += 1.0
            
    if vec.sum() < 2.0:
        return False
            
    inputs = {_shortcut_session.get_inputs()[0].name: np.array([vec])}
    outputs = _shortcut_session.run(None, inputs)[0][0]
    
    probs = np.exp(outputs) / np.sum(np.exp(outputs))
    best_idx = int(np.argmax(probs))
    best_prob = float(probs[best_idx])
    
    # Increase threshold to prevent false positives on conversational commands
    if best_prob < 0.85:
        return False
        
    # Skip if it's a long conversational sentence
    if len(command.split()) > 4 or len(command) > 30:
        return False
        
    import subprocess
    actions = {
        0: (lambda: _open_url_in_browser("https://www.google.com"), "Open Browser"),
        1: (lambda: _open_url_in_browser("https://www.youtube.com"), "Open YouTube"),
        2: (lambda: _combo(VK_LALT, VK_F4), "Close Window"),
        3: (_minimize_active_window, "Minimize Window"),
        4: (lambda: _combo(VK_LCTRL, VK_C), "Copy"),
        5: (lambda: _combo(VK_LCTRL, VK_V), "Paste"),
        6: (lambda: _combo(0xAF), "Volume Up"),
        7: (lambda: _combo(0xAE), "Volume Down"),
    }
    
    if best_idx in actions:
        fn, desc = actions[best_idx]
        logger.info(f"[Shortcuts] ⚡ AI Shortcut Matched '{desc}' ({best_prob*100:.1f}%)")
        fn()
        return True
    return False

def try_shortcut(command: str) -> bool:
    """
    Check if the command matches a known shortcut and execute it immediately.
    Returns True if matched and executed, False otherwise.
    """
    lower = command.lower().strip()
    
    for pattern, action_fn, description in _SHORTCUT_MAP:
        import re
        match = re.search(pattern, lower)
        if match:
            logger.info(f"[Shortcuts] ⚡ Matched '{description}'")
            try:
                import inspect, time
                sig = inspect.signature(action_fn)
                if len(sig.parameters) == 1:
                    result = action_fn(match)
                else:
                    result = action_fn()
                time.sleep(0.3)
                return result is not False  # None or True = success
            except Exception as e:
                logger.warning(f"[Shortcuts] Action failed: {e}")
                return False

    # Try fuzzy ONNX model as fallback
    if _try_onnx_shortcut(lower):
        import time
        time.sleep(0.1)
        return True

    return False
