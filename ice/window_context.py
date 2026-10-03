"""
ice/window_context.py
──────────────────────
Active window context detection for Ice AI.

Detects which window is currently focused and provides its title, 
app name, and screen position. This context is injected into the
brain prompt so the AI knows exactly what it's interacting with
without needing to guess from the screenshot.
"""

from __future__ import annotations

import re
from dataclasses import dataclass
from typing import Optional

from loguru import logger


@dataclass
class WindowContext:
    title: str
    app_name: str
    x: int
    y: int
    width: int
    height: int

    def to_prompt_text(self) -> str:
        """Format as a short context string for the brain prompt."""
        return (
            f"ACTIVE WINDOW: \"{self.title}\"\n"
            f"APP: {self.app_name}\n"
            f"WINDOW BOUNDS: {self.width}x{self.height} at ({self.x},{self.y})"
        )

    def get_app_type(self) -> str:
        """Infer the app category for better brain routing."""
        title_lower = self.title.lower()
        app_lower = self.app_name.lower()

        if any(x in app_lower for x in ("chrome", "firefox", "edge", "opera", "brave")):
            return "browser"
        if any(x in app_lower for x in ("code", "pycharm", "idea", "vim", "notepad")):
            return "editor"
        if any(x in title_lower for x in ("file explorer", "this pc", "documents")):
            return "file_manager"
        if any(x in app_lower for x in ("excel", "word", "powerpoint", "sheets")):
            return "office"
        if any(x in app_lower for x in ("photoshop", "illustrator", "gimp", "blender")):
            return "creative"
        return "desktop"


def coerce_window_context(value) -> Optional[WindowContext]:
    """Normalize kernel dictionaries and native contexts for prompt use."""
    if isinstance(value, WindowContext):
        return value
    if not isinstance(value, dict):
        return None
    try:
        return WindowContext(
            title=str(value.get("title", "") or ""),
            app_name=str(value.get("app_name", value.get("app", "")) or ""),
            x=int(value.get("x", 0) or 0),
            y=int(value.get("y", 0) or 0),
            width=int(value.get("width", 0) or 0),
            height=int(value.get("height", 0) or 0),
        )
    except (TypeError, ValueError):
        return None


def get_active_window() -> Optional[WindowContext]:
    """
    Get the currently focused window's context.
    Returns None if detection fails (non-blocking).
    """
    # Strategy 1: pygetwindow (most reliable on Windows)
    try:
        import pygetwindow as gw
        win = gw.getActiveWindow()
        if win and win.title:
            # Extract app name from title (usually "Page - App Name" format)
            title = win.title.strip()
            parts = re.split(r"\s*[-–—|]\s*", title)
            app_name = parts[-1] if len(parts) > 1 else title
            if title.lower() in {"home", "this pc", "documents", "downloads", "desktop"}:
                app_name = "File Explorer"
            try:
                import ctypes
                import psutil
                hwnd = ctypes.windll.user32.GetForegroundWindow()
                pid = ctypes.c_ulong()
                ctypes.windll.user32.GetWindowThreadProcessId(hwnd, ctypes.byref(pid))
                if psutil.Process(pid.value).name().lower() == "explorer.exe":
                    app_name = "File Explorer"
            except Exception:
                pass

            return WindowContext(
                title=title,
                app_name=app_name,
                x=win.left,
                y=win.top,
                width=win.width,
                height=win.height,
            )
    except Exception as e:
        logger.debug(f"[WindowContext] pygetwindow failed: {e}")

    # Strategy 2: Win32 API fallback
    try:
        import ctypes
        import ctypes.wintypes

        user32 = ctypes.windll.user32
        hwnd = user32.GetForegroundWindow()

        # Get window title
        length = user32.GetWindowTextLengthW(hwnd)
        buf = ctypes.create_unicode_buffer(length + 1)
        user32.GetWindowTextW(hwnd, buf, length + 1)
        title = buf.value.strip()

        # Get window rect
        rect = ctypes.wintypes.RECT()
        user32.GetWindowRect(hwnd, ctypes.byref(rect))

        parts = re.split(r"\s*[-–—|]\s*", title)
        app_name = parts[-1] if len(parts) > 1 else title
        if title.lower() in {"home", "this pc", "documents", "downloads", "desktop"}:
            app_name = "File Explorer"

        # Fallback for Windows 11 UWP apps (like Notepad) that have empty titles initially
        if not title:
            try:
                import psutil
                pid = ctypes.c_ulong()
                user32.GetWindowThreadProcessId(hwnd, ctypes.byref(pid))
                if pid.value > 0:
                    proc_name = psutil.Process(pid.value).name().lower()
                    if "notepad" in proc_name:
                        app_name = "Notepad"
                        title = "Untitled - Notepad"
            except Exception as pe:
                logger.debug(f"[WindowContext] psutil fallback failed: {pe}")

        if not title and not app_name:
            return None

        return WindowContext(
            title=title,
            app_name=app_name,
            x=rect.left,
            y=rect.top,
            width=rect.right - rect.left,
            height=rect.bottom - rect.top,
        )
    except Exception as e:
        logger.debug(f"[WindowContext] Win32 fallback failed: {e}")

    return None


def get_all_windows() -> list[str]:
    """
    Get a list of all currently open, visible application window titles.
    This provides 'X-Ray' vision to the agent so it knows what is running
    even if it's occluded or minimized.
    """
    windows = []
    try:
        import pygetwindow as gw
        titles = gw.getAllTitles()
        # Filter out empty titles and common background/system processes
        ignore_list = ["", "Program Manager", "Settings", "Microsoft Text Input Application"]
        for t in titles:
            t = t.strip()
            if t and t not in ignore_list:
                windows.append(t)
    except Exception as e:
        logger.debug(f"[WindowContext] get_all_windows failed: {e}")
    
    return windows
