"""
ice/whatsapp_desktop.py
───────────────────────
Drives the native Windows WhatsApp Desktop app via pyautogui and Win32.
No browser. No Playwright. No QR codes.
The app must be installed (Microsoft Store or whatsapp.com/download).

Flow for send_message(contact, text):
  1. Focus / open WhatsApp window (Win32 force foreground / restore / URI launch)
  2. Dismiss transient UI (view once, modals, image viewers) via Esc
  3. Press Ctrl+F / Ctrl+K to focus search box with settle pause
  4. Paste normalized contact name → wait for search results → select top match
  5. Settle delay → paste message via clipboard (pyperclip) → safety delay → press Enter
"""

from __future__ import annotations

import io
import os
import re
import struct
import subprocess
import time
from pathlib import Path
from typing import Any
from loguru import logger

try:
    import pyautogui
    import pygetwindow as gw
    _HAS_GUI = True
except ImportError:
    _HAS_GUI = False

try:
    import win32gui
    import win32con
    import win32process
    import win32clipboard
    _HAS_WIN32 = True
except ImportError:
    _HAS_WIN32 = False


# ── Clipboard safety helpers ──────────────────────────────────────────────────

def _safe_clipboard_copy(text: str, retries: int = 3) -> bool:
    """Copy text to clipboard with retries against OS clipboard locks."""
    for attempt in range(retries):
        try:
            import pyperclip
            pyperclip.copy(text)
            return True
        except Exception as exc:
            logger.debug(f"[WA-Desktop] pyperclip copy attempt {attempt+1} failed: {exc}")
            time.sleep(0.08)

    if _HAS_WIN32:
        for attempt in range(retries):
            try:
                win32clipboard.OpenClipboard()
                win32clipboard.EmptyClipboard()
                win32clipboard.SetClipboardText(text, win32con.CF_UNICODETEXT)
                win32clipboard.CloseClipboard()
                return True
            except Exception:
                try:
                    win32clipboard.CloseClipboard()
                except Exception:
                    pass
                time.sleep(0.08)

    return False


def _poll_until(predicate, timeout: float = 10.0, initial_interval: float = 0.15, max_interval: float = 0.8) -> Any:
    """Poll `predicate()` with bounded exponential backoff until truthy or timeout."""
    deadline = time.monotonic() + timeout
    interval = initial_interval
    while True:
        try:
            res = predicate()
            if res:
                return res
        except Exception:
            pass
        remaining = deadline - time.monotonic()
        if remaining <= 0:
            return None
        time.sleep(min(interval, remaining))
        interval = min(max_interval, interval * 1.4)


def _discover_whatsapp_aumid() -> str:
    """Discover Microsoft Store WhatsApp AUMID, falling back to the standard Store ID."""
    default_aumid = "5319275A.WhatsAppDesktop_cv1g1gvanyjgm!App"
    try:
        out = subprocess.check_output(
            ["powershell", "-NoProfile", "-Command",
             "Get-StartApps | Where-Object { $_.Name -like '*WhatsApp*' } | Select-Object -First 1 -ExpandProperty AppID"],
            text=True,
            timeout=3.0,
            stderr=subprocess.DEVNULL,
        ).strip()
        if out:
            return out
    except Exception:
        pass
    return default_aumid


def _launch_whatsapp_process() -> bool:
    """Launch WhatsApp Desktop via UWP/WinUI3 AppsFolder AUMID and whatsapp:// URI."""
    launched = False
    aumid = _discover_whatsapp_aumid()
    try:
        subprocess.Popen(["explorer.exe", f"shell:AppsFolder\\{aumid}"], shell=False)
        launched = True
    except Exception as exc:
        logger.debug(f"[WA-Desktop] AppsFolder launch failed: {exc}")

    if not launched:
        try:
            subprocess.Popen(["cmd", "/c", "start", "whatsapp://"], shell=False)
            launched = True
        except Exception:
            try:
                subprocess.Popen(["explorer.exe", "whatsapp://"], shell=False)
                launched = True
            except Exception:
                pass
    return launched


# ── Window management ─────────────────────────────────────────────────────────

def _find_whatsapp_hwnd() -> int | None:
    """Find the best matching HWND for WhatsApp Desktop across Electron, UWP, and WinUI."""
    if not _HAS_WIN32:
        return None
    candidates = []

    def _cb(hwnd, _):
        try:
            title = win32gui.GetWindowText(hwnd) or ""
            class_name = win32gui.GetClassName(hwnd) or ""
            title_lower = title.lower()
            class_lower = class_name.lower()

            # Process name check via PID
            proc_match = False
            try:
                import psutil
                _, pid = win32process.GetWindowThreadProcessId(hwnd)
                if pid:
                    pname = psutil.Process(pid).name().lower()
                    if "whatsapp" in pname:
                        proc_match = True
            except Exception:
                pass

            title_match = "whatsapp" in title_lower
            class_match = class_lower in (
                "whatsapp", "chrome_widgetwin_1", "winuidesktopwin32windowclass", "applicationframewindow"
            )

            if title_match or proc_match:
                is_visible = win32gui.IsWindowVisible(hwnd)
                is_iconic = win32gui.IsIconic(hwnd)
                rect = win32gui.GetWindowRect(hwnd)
                width = rect[2] - rect[0]
                height = rect[3] - rect[1]

                score = 0
                if is_visible:
                    score += 25
                if not is_iconic:
                    score += 15
                if width > 300 and height > 300:
                    score += 30
                elif width > 100 and height > 100:
                    score += 15
                if title_match:
                    score += 20
                if proc_match:
                    score += 25
                if class_match:
                    score += 10

                candidates.append((score, hwnd, title))
        except Exception:
            pass

    try:
        win32gui.EnumWindows(_cb, None)
    except Exception as exc:
        logger.debug(f"[WA-Desktop] EnumWindows note: {exc}")

    if candidates:
        candidates.sort(key=lambda x: x[0], reverse=True)
        return candidates[0][1]
    return None


def _find_whatsapp_window() -> str | None:
    """Return the WhatsApp window title if it is open, else None."""
    hwnd = _find_whatsapp_hwnd()
    if hwnd and _HAS_WIN32:
        try:
            return win32gui.GetWindowText(hwnd) or "WhatsApp"
        except Exception:
            return "WhatsApp"

    if _HAS_GUI:
        try:
            wins = [w for w in gw.getAllWindows() if "whatsapp" in w.title.lower()]
            if wins:
                return wins[0].title
        except Exception:
            pass

    return None


def _force_foreground_win32(hwnd: int) -> bool:
    """Bypass Windows foreground activation lock and bring window to front."""
    if not _HAS_WIN32:
        return False
    try:
        import ctypes
        user32 = ctypes.windll.user32

        # Allow SetForegroundWindow from any process
        try:
            user32.AllowSetForegroundWindow(-1)
        except Exception:
            pass

        # 1. Restore if minimized
        if win32gui.IsIconic(hwnd):
            win32gui.ShowWindow(hwnd, win32con.SW_RESTORE)
        else:
            win32gui.ShowWindow(hwnd, win32con.SW_SHOW)

        # 2. Attach thread input to bypass Windows SetForegroundWindow lock
        current_thread_id = win32process.GetCurrentThreadId()
        window_thread_id, _ = win32process.GetWindowThreadProcessId(hwnd)
        attached = False
        if current_thread_id and window_thread_id and current_thread_id != window_thread_id:
            try:
                attached = bool(user32.AttachThreadInput(current_thread_id, window_thread_id, True))
            except Exception:
                attached = False

        # 3. Simulate an Alt tap to grant foreground activation rights
        try:
            user32.keybd_event(0x12, 0, 0, 0)  # Alt down
            user32.keybd_event(0x12, 0, 2, 0)  # Alt up
        except Exception:
            pass

        win32gui.BringWindowToTop(hwnd)
        win32gui.SetForegroundWindow(hwnd)

        # Secondary fallback if still not foreground: SwitchToThisWindow
        try:
            if win32gui.GetForegroundWindow() != hwnd:
                user32.SwitchToThisWindow(hwnd, True)
        except Exception:
            pass

        if attached:
            try:
                user32.AttachThreadInput(current_thread_id, window_thread_id, False)
            except Exception:
                pass

        # Verify foreground actually succeeded (with brief dynamic poll)
        if _poll_until(lambda: win32gui.GetForegroundWindow() == hwnd, timeout=1.5, initial_interval=0.1, max_interval=0.3):
            return True
        # Final fallback: ShowWindow + SetForegroundWindow once more
        try:
            win32gui.ShowWindow(hwnd, win32con.SW_RESTORE)
            win32gui.SetForegroundWindow(hwnd)
            time.sleep(0.2)
        except Exception:
            pass
        return win32gui.GetForegroundWindow() == hwnd
    except Exception as exc:
        logger.debug(f"[WA-Desktop] _force_foreground_win32 note: {exc}")
        return False


def _focus_existing_whatsapp_window(title_or_hwnd: str | int | None = None) -> bool:
    """Restore and foreground an existing WhatsApp window reliably."""
    if _HAS_WIN32:
        hwnd = title_or_hwnd if isinstance(title_or_hwnd, int) else _find_whatsapp_hwnd()
        if hwnd and _force_foreground_win32(hwnd):
            return True

    if _HAS_GUI:
        try:
            title_query = str(title_or_hwnd) if isinstance(title_or_hwnd, str) else "WhatsApp"
            wins = gw.getWindowsWithTitle(title_query)
            if not wins:
                wins = [w for w in gw.getAllWindows() if "whatsapp" in w.title.lower()]
            if wins:
                window = wins[0]
                if getattr(window, "isMinimized", False):
                    window.restore()
                window.activate()
                time.sleep(0.5)
                return True
        except Exception as exc:
            logger.debug(f"[WA-Desktop] pygetwindow activation note: {exc}")

    return False


def _focus_or_open_whatsapp(timeout: float = 20.0) -> bool:
    """Bring WhatsApp to foreground. Launch it if not running and wait for readiness."""
    # Step 1: Check if WhatsApp is already open
    hwnd = _find_whatsapp_hwnd()
    if hwnd:
        logger.info(f"[WA-Desktop] WhatsApp already running (hwnd={hwnd}). Bringing to foreground.")
        if _focus_existing_whatsapp_window(hwnd):
            return True
        logger.warning("[WA-Desktop] Window found but foregrounding failed. Retrying via launch...")

    # Step 2: Not running or foreground failed — launch via AppsFolder / URI
    logger.info("[WA-Desktop] Launching WhatsApp Desktop (cold start)...")
    _launch_whatsapp_process()

    def _window_ready():
        h = _find_whatsapp_hwnd()
        if not h:
            return None
        if _HAS_WIN32:
            try:
                rect = win32gui.GetWindowRect(h)
                if (rect[2] - rect[0]) < 250 or (rect[3] - rect[1]) < 250:
                    return None  # Ignore tiny splash/helper windows
            except Exception:
                pass
        return h

    hwnd = _poll_until(_window_ready, timeout=timeout, initial_interval=0.3, max_interval=1.0)
    if hwnd and _focus_existing_whatsapp_window(hwnd):
        # Wait briefly if splash/loading screen is still visible
        _poll_until(
            lambda: not any(w in _screenshot_and_ocr() for w in ("starting whatsapp", "loading your chats")),
            timeout=5.0,
            initial_interval=0.4,
            max_interval=1.0,
        )
        logger.info("[WA-Desktop] WhatsApp opened and focused successfully.")
        return True

    logger.error("[WA-Desktop] Could not open/focus WhatsApp within timeout.")
    return False


# ── OCR-based helpers ─────────────────────────────────────────────────────────

def _screenshot_and_ocr() -> str:
    """Take a screenshot and return OCR text in lowercase."""
    try:
        from ice.ocr import ocr_screenshot
        img = None
        try:
            from ice.capture import grab
            img = grab()
        except Exception:
            if _HAS_GUI:
                img = pyautogui.screenshot()
        if img is None:
            return ""
        return ocr_screenshot(img).lower()
    except Exception:
        return ""


def _wait_for_text(text: str, timeout: float = 8.0) -> bool:
    """Wait until OCR finds text on screen."""
    deadline = time.time() + timeout
    while time.time() < deadline:
        if text.lower() in _screenshot_and_ocr():
            return True
        time.sleep(0.5)
    return False


# ── Name normalization & variants ─────────────────────────────────────────────

def _normalize_contact_name(contact: str) -> str:
    """Clean contact name from prompt noise, AI context, and action verbs."""
    c = contact.strip()
    # Strip AI context metadata
    c = re.sub(r"\.?\s*[Aa]dditional\s+user\s+context\s*:\s*.*$", "", c, flags=re.IGNORECASE).strip()
    # Strip leading command preambles ("send a message to Ada", "whatsapp to Mom")
    c = re.sub(r"^(?:send\s+)?(?:a\s+)?(?:message|text|whatsapp)\s+to\s+", "", c, flags=re.IGNORECASE).strip()
    # Strip trailing platform context ("in whatsapp", "via whatsapp")
    c = re.sub(r"\s+(?:in|on|via|using)\s+(?:w[ha]t[a-z]{0,2}app|whats?\s?app).*", "", c, flags=re.IGNORECASE).strip()
    # Strip outer quotes
    c = c.strip("'\"`").strip()

    # Phone number clean-up if contact is primarily digits/phone symbols
    digits_only = re.sub(r"\D", "", c)
    if len(digits_only) >= 7 and len(digits_only) / max(1, len(c)) > 0.6:
        # Keep leading + if present
        if c.startswith("+"):
            return f"+{digits_only}"
        return digits_only

    return c


def _name_variants(contact: str) -> list[str]:
    """Generate multiple search strings for a contact name."""
    c = _normalize_contact_name(contact)
    if not c:
        return []

    variants = [c]

    # Title-cased version
    if c.title() not in variants:
        variants.append(c.title())

    # Lower-cased version
    if c.lower() not in variants:
        variants.append(c.lower())

    # Spaced initials or unspaced name variants
    if " " not in c and len(c) > 1 and not c.isdigit():
        spaced = c[0] + " " + c[1:]
        variants.append(spaced)
        variants.append(spaced.title())

    # Multi-word names: reversed first/last and first-token-only
    tokens = c.split()
    if len(tokens) >= 2:
        reversed_name = f"{tokens[-1]} {' '.join(tokens[:-1])}"
        if reversed_name not in variants:
            variants.append(reversed_name)
        if reversed_name.title() not in variants:
            variants.append(reversed_name.title())
        first_token = tokens[0]
        if first_token not in variants:
            variants.append(first_token)
        if first_token.title() not in variants:
            variants.append(first_token.title())

    # Deduplicate while preserving order (case-insensitive check)
    seen = set()
    unique = []
    for v in variants:
        v_clean = v.strip()
        if v_clean and v_clean.lower() not in seen:
            seen.add(v_clean.lower())
            unique.append(v_clean)

    return unique


# ── Transient UI handling ─────────────────────────────────────────────────────

def _dismiss_transient_whatsapp_ui() -> None:
    """Close open media viewers, dialogs, and stale search panes safely.

    WhatsApp uses Escape to leave an opened image/video/document viewer.
    A short bounded sequence prevents following contact search from typing
    into an image viewer or search filter. Escape does not send or delete messages.
    """
    if not _HAS_GUI:
        return

    for _ in range(3):
        pyautogui.press("esc")
        time.sleep(0.15)


def _open_contact_search(shortcut: str = "ctrl+f") -> None:
    """Open WhatsApp's contact search bar reliably."""
    if not _HAS_GUI:
        return
    pyautogui.press("esc")
    time.sleep(0.15)
    keys = shortcut.lower().split("+")
    pyautogui.hotkey(*keys)
    time.sleep(0.6)  # Settle pause for search box to gain focus


def _verify_active_chat(contact: str, screen_text: str = "") -> bool:
    """Verify that the currently active chat matches the contact."""
    if not contact:
        return False

    negative_terms = ("no chats", "not found", "no contacts", "no results", "no matching")
    if screen_text and any(err in screen_text for err in negative_terms):
        return False

    # 1. Window title match
    try:
        title = _find_whatsapp_window() or ""
        if contact.lower() in title.lower():
            return True
    except Exception:
        pass

    # 2. OCR screen text match
    if not screen_text:
        screen_text = _screenshot_and_ocr()
    if screen_text:
        if any(err in screen_text for err in negative_terms):
            return False
        first_token = contact.strip().split()[0].lower() if contact.strip() else ""
        if contact.lower() in screen_text or (len(first_token) > 2 and first_token in screen_text):
            return True

    return True  # If inconclusive, proceed rather than aborting


# ── Core send functions ───────────────────────────────────────────────────────

def _open_chat(contact: str) -> bool:
    """Focus WhatsApp and smoothly open a chat with contact."""
    # 1. Focus / open WhatsApp
    if not _focus_or_open_whatsapp():
        return False

    if _HAS_GUI:
        pyautogui.PAUSE = 0.03

    norm_contact = _normalize_contact_name(contact)
    if not norm_contact:
        return False
    logger.info(f"[WA-Desktop] Opening chat for '{norm_contact}' smoothly")

    # Fast-path for direct phone numbers: whatsapp://send?phone=...
    digits = re.sub(r"\D", "", norm_contact)
    if len(digits) >= 9 and len(digits) / max(1, len(norm_contact)) > 0.6:
        phone = f"+{digits}" if norm_contact.startswith("+") else digits
        try:
            logger.info(f"[WA-Desktop] Direct phone URI navigation: whatsapp://send?phone={phone}")
            subprocess.Popen(["cmd", "/c", "start", f"whatsapp://send?phone={phone}"], shell=False)
            time.sleep(0.8)
            return True
        except Exception as e:
            logger.debug(f"[WA-Desktop] Phone URI fallback: {e}")

    # 2. Dismiss transient UI (view once, modals, image viewers) via Esc (3 presses)
    _dismiss_transient_whatsapp_ui()

    # 3. Focus WhatsApp search bar: Ctrl+K is global search in Windows WhatsApp
    pyautogui.hotkey("ctrl", "k")
    time.sleep(0.25)
    pyautogui.hotkey("ctrl", "a")
    time.sleep(0.05)

    # 4. Fast clipboard paste of contact name (avoids dropped characters)
    if _safe_clipboard_copy(norm_contact):
        pyautogui.hotkey("ctrl", "v")
    else:
        pyautogui.typewrite(norm_contact, interval=0.02)

    # Settle pause for search dropdown to filter results
    time.sleep(0.4)

    # Press Enter to open the top matching contact
    pyautogui.press("enter")
    time.sleep(0.5)

    # 5. Verify search success via OCR
    screen_text = _screenshot_and_ocr()
    negative_terms = ("no chats", "not found", "no contacts", "no results", "no matching")
    has_negative = any(err in screen_text for err in negative_terms)

    if has_negative:
        # Try alternate name variants if primary had no matches
        opened = False
        variants = [v for v in _name_variants(norm_contact) if v.lower() != norm_contact.lower()]
        for term in variants:
            logger.info(f"[WA-Desktop] Trying fallback variant: '{term}'")
            pyautogui.hotkey("ctrl", "a")
            time.sleep(0.05)
            if _safe_clipboard_copy(term):
                pyautogui.hotkey("ctrl", "v")
            else:
                pyautogui.typewrite(term, interval=0.02)
            time.sleep(0.4)
            pyautogui.press("enter")
            time.sleep(0.5)
            screen_text = _screenshot_and_ocr()
            if not any(err in screen_text for err in negative_terms):
                opened = True
                break

        if not opened:
            logger.error(f"[WA-Desktop] Contact search failed for '{norm_contact}'. No matching contacts found.")
            # Clear search box with Esc to avoid leaving stale search state
            pyautogui.press("esc")
            time.sleep(0.1)
            return False

    return True


def send_message(contact: str, text: str) -> bool:
    """Send a WhatsApp message to `contact` using the Windows desktop app smoothly."""
    if not _HAS_GUI:
        logger.error("[WA-Desktop] pyautogui not available.")
        return False

    contact = _normalize_contact_name(contact)
    if not _open_chat(contact):
        logger.error(f"[WA-Desktop] Aborting send_message: chat with '{contact}' could not be opened.")
        return False

    # Focus chat input area directly if window rect is available
    hwnd = _find_whatsapp_hwnd()
    if hwnd and _HAS_WIN32:
        try:
            rect = win32gui.GetWindowRect(hwnd)
            w = rect[2] - rect[0]
            h = rect[3] - rect[1]
            if w > 200 and h > 200:
                click_x = rect[0] + int(w * 0.65)
                click_y = rect[1] + h - 45
                pyautogui.click(click_x, click_y)
                time.sleep(0.15)
        except Exception:
            pass

    # Paste message cleanly via clipboard (reliable for multi-line, unicode, emojis)
    pasted = _safe_clipboard_copy(text)
    if pasted:
        time.sleep(0.05)
        pyautogui.hotkey("ctrl", "v")
        time.sleep(0.2)  # Settle pause for WhatsApp DOM to register text before Enter
    else:
        logger.warning("[WA-Desktop] Clipboard copy failed, falling back to typewrite.")
        pyautogui.typewrite(text, interval=0.03)
        time.sleep(0.2)

    pyautogui.press("enter")
    time.sleep(0.3)

    logger.info(f"[WA-Desktop] ✓ Sent message to '{contact}' smoothly.")
    return True


def _copy_image_or_file_to_clipboard(path_or_str: str) -> bool:
    """Put an image (CF_DIB) or file (CF_HDROP) into the Windows Clipboard reliably."""
    # 1. If valid file on disk
    if path_or_str != "clipboard" and os.path.exists(path_or_str):
        # A. Try loading as image via PIL
        try:
            from PIL import Image
            img = Image.open(path_or_str)
            output = io.BytesIO()
            img.convert("RGB").save(output, "BMP")
            data = output.getvalue()[14:]  # Strip 14-byte BMP header for CF_DIB
            output.close()

            if _HAS_WIN32:
                for _ in range(3):
                    try:
                        win32clipboard.OpenClipboard()
                        win32clipboard.EmptyClipboard()
                        win32clipboard.SetClipboardData(win32clipboard.CF_DIB, data)
                        win32clipboard.CloseClipboard()
                        logger.info(f"[WA-Desktop] Copied image {path_or_str} to clipboard via CF_DIB.")
                        return True
                    except Exception:
                        try:
                            win32clipboard.CloseClipboard()
                        except Exception:
                            pass
                        time.sleep(0.1)
        except Exception as img_exc:
            logger.debug(f"[WA-Desktop] Image load note: {img_exc}")

        # B. File drop (CF_HDROP) for documents, audio, videos, or raw files
        if _HAS_WIN32:
            try:
                abs_path = os.path.abspath(path_or_str)
                offset = 20
                header = struct.pack("IIIIi", offset, 0, 0, 0, 1)  # standard DROPFILES header, wide=1
                data = abs_path + "\0\0"
                payload = header + data.encode("utf-16le")

                for _ in range(3):
                    try:
                        win32clipboard.OpenClipboard()
                        win32clipboard.EmptyClipboard()
                        win32clipboard.SetClipboardData(win32clipboard.CF_HDROP, payload)
                        win32clipboard.CloseClipboard()
                        logger.info(f"[WA-Desktop] Copied file {abs_path} to clipboard via CF_HDROP.")
                        return True
                    except Exception:
                        try:
                            win32clipboard.CloseClipboard()
                        except Exception:
                            pass
                        time.sleep(0.1)
            except Exception as drop_exc:
                logger.debug(f"[WA-Desktop] CF_HDROP clipboard error: {drop_exc}")

    # 2. If 'clipboard' or file not found, grab a fresh screenshot directly
    try:
        from ice.capture import grab
        img = grab()
        temp_dir = Path.home() / ".ice" / "cache"
        temp_dir.mkdir(parents=True, exist_ok=True)
        img.save(str(temp_dir / "latest_screenshot.png"))

        output = io.BytesIO()
        img.convert("RGB").save(output, "BMP")
        data = output.getvalue()[14:]
        output.close()

        if _HAS_WIN32:
            for _ in range(3):
                try:
                    win32clipboard.OpenClipboard()
                    win32clipboard.EmptyClipboard()
                    win32clipboard.SetClipboardData(win32clipboard.CF_DIB, data)
                    win32clipboard.CloseClipboard()
                    logger.info("[WA-Desktop] Captured screen directly and copied to clipboard via CF_DIB.")
                    return True
                except Exception:
                    try:
                        win32clipboard.CloseClipboard()
                    except Exception:
                        pass
                    time.sleep(0.1)
    except Exception as e:
        logger.warning(f"[WA-Desktop] Direct screenshot clipboard error: {e}")

    return False


def send_media(contact: str, media_path: str, caption: str = "") -> bool:
    """Send a media file or screenshot to `contact`."""
    if not _HAS_GUI:
        logger.error("[WA-Desktop] pyautogui not available.")
        return False

    contact = _normalize_contact_name(contact)

    # Place image or file on clipboard
    if not _copy_image_or_file_to_clipboard(media_path):
        logger.error(f"[WA-Desktop] Failed to place media '{media_path}' on clipboard.")
        return False

    if not _open_chat(contact):
        return False

    time.sleep(0.5)

    # Paste image into WhatsApp chat
    pyautogui.hotkey("ctrl", "v")
    time.sleep(2.0)  # Wait for media preview dialog to settle

    if caption:
        caption_copied = _safe_clipboard_copy(caption)
        if caption_copied:
            time.sleep(0.1)
            pyautogui.hotkey("ctrl", "v")
            time.sleep(0.4)
        else:
            pyautogui.typewrite(caption, interval=0.03)
            time.sleep(0.4)

    pyautogui.press("enter")
    time.sleep(1.0)

    logger.info(f"[WA-Desktop] ✓ Sent media to '{contact}'.")
    return True


def send_voice_note(contact: str, audio_path: str = "", duration_s: float = 5.0) -> bool:
    """Record or take an audio file and send as a WhatsApp voice note / audio message."""
    if not _HAS_GUI:
        logger.error("[WA-Desktop] pyautogui not available.")
        return False

    file_to_send = audio_path
    if not file_to_send or not os.path.exists(file_to_send):
        try:
            import sounddevice as sd
            import wave
            temp_dir = Path.home() / ".ice" / "cache"
            temp_dir.mkdir(parents=True, exist_ok=True)
            temp_file = temp_dir / f"voicenote_{int(time.time())}.wav"

            sample_rate = 44100
            duration = max(1.0, float(duration_s))
            logger.info(f"[WA-Desktop] 🎙️ Recording voice note for {duration:.1f}s...")
            audio_data = sd.rec(int(duration * sample_rate), samplerate=sample_rate, channels=1, dtype="int16")
            sd.wait()

            with wave.open(str(temp_file), "wb") as wf:
                wf.setnchannels(1)
                wf.setsampwidth(2)
                wf.setframerate(sample_rate)
                wf.writeframes(audio_data.tobytes())

            file_to_send = str(temp_file)
            logger.info(f"[WA-Desktop] ✓ Recorded voice note to {file_to_send}")
        except Exception as e:
            logger.error(f"[WA-Desktop] Failed to record voice note: {e}")
            return False

    return send_media(contact, file_to_send)


def open_chat(contact: str) -> bool:
    """Open WhatsApp and focus the specified contact's chat."""
    if not _HAS_GUI:
        return False
    return _open_chat(contact)


def search_messages(query: str) -> bool:
    """Focus WhatsApp and search for a message or contact."""
    if not _HAS_GUI:
        return False
    if not _focus_or_open_whatsapp():
        return False
    time.sleep(0.5)
    _open_contact_search(shortcut="ctrl+f")
    pyautogui.hotkey("ctrl", "a")
    time.sleep(0.1)
    pyautogui.press("backspace")
    pasted = _safe_clipboard_copy(query)
    if pasted:
        pyautogui.hotkey("ctrl", "v")
    else:
        pyautogui.typewrite(query, interval=0.04)
    time.sleep(1.0)
    logger.info(f"[WA-Desktop] ✓ Searched WhatsApp for: '{query}'")
    return True


# ── Safe execution wrappers ───────────────────────────────────────────────────

def send_message_safe(contact: str, text: str) -> bool:
    try:
        return send_message(contact, text)
    except Exception as e:
        logger.error(f"[WA-Desktop] send_message_safe error: {e}")
        return False


def send_media_safe(contact: str, media_path: str, caption: str = "") -> bool:
    try:
        return send_media(contact, media_path, caption)
    except Exception as e:
        logger.error(f"[WA-Desktop] send_media_safe error: {e}")
        return False


def send_voice_note_safe(contact: str, audio_path: str = "", duration_s: float = 5.0) -> bool:
    try:
        return send_voice_note(contact, audio_path, duration_s)
    except Exception as e:
        logger.error(f"[WA-Desktop] send_voice_note_safe error: {e}")
        return False


def open_chat_safe(contact: str) -> bool:
    try:
        return open_chat(contact)
    except Exception as e:
        logger.error(f"[WA-Desktop] open_chat_safe error: {e}")
        return False


def search_messages_safe(query: str) -> bool:
    try:
        return search_messages(query)
    except Exception as e:
        logger.error(f"[WA-Desktop] search_messages_safe error: {e}")
        return False
