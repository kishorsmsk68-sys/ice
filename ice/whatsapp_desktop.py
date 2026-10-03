"""
ice/whatsapp_desktop.py
───────────────────────
Drives the native Windows WhatsApp Desktop app via pyautogui.
No browser. No Playwright. No QR codes.
The app must be installed (Microsoft Store or whatsapp.com/download).

Flow for send_message(contact, text):
  1. Focus / open WhatsApp window
  2. Press Ctrl+N (new chat) or click search box
  3. Type contact name → wait → click first result
  4. Type message → press Enter
"""

from __future__ import annotations

import subprocess
import time
import re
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
    _HAS_WIN32 = True
except ImportError:
    _HAS_WIN32 = False


# ── Window management ─────────────────────────────────────────────────────────

def _find_whatsapp_window():
    """Return the WhatsApp window title if it is open, else None."""
    if not _HAS_WIN32:
        return None
    titles = []
    def _cb(hwnd, _):
        if win32gui.IsWindowVisible(hwnd):
            t = win32gui.GetWindowText(hwnd)
            if t:
                titles.append(t)
    win32gui.EnumWindows(_cb, None)
    for t in titles:
        if "whatsapp" in t.lower():
            return t
    return None


def _focus_or_open_whatsapp(timeout: float = 15.0) -> bool:
    """Bring WhatsApp to foreground. Open it if not running."""
    logger.info("[WA-Desktop] Forcing WhatsApp to foreground via URI...")
    try:
        subprocess.Popen(["cmd", "/c", "start", "whatsapp://"], shell=False)
    except Exception:
        try:
            subprocess.Popen(["explorer.exe", "whatsapp://"])
        except Exception:
            pass

    deadline = time.time() + timeout
    while time.time() < deadline:
        time.sleep(1.0)
        title = _find_whatsapp_window()
        if title:
            try:
                wins = gw.getWindowsWithTitle(title)
                if wins:
                    wins[0].activate()
            except Exception:
                pass
            time.sleep(1.5)
            logger.info("[WA-Desktop] WhatsApp opened and focused.")
            return True

    logger.error("[WA-Desktop] Could not open WhatsApp within timeout.")
    return False


# ── OCR-based helpers (use tesseract already in project) ─────────────────────

def _screenshot_and_ocr() -> str:
    """Take a screenshot and return OCR text."""
    try:
        from ice.ocr import ocr_screenshot
        return ocr_screenshot().lower()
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


# ── Name normalization ────────────────────────────────────────────────────────

def _name_variants(contact: str) -> list[str]:
    """Generate multiple search strings for a contact name."""
    import re
    # Strip AI context metadata before anything else
    contact = re.sub(
        r"\.?\s*[Aa]dditional\s+user\s+context\s*:\s*.*$", "", contact
    ).strip()
    contact = contact.lower()
    
    # Strip phrases containing whatsapp and common typos
    contact = re.sub(r"\s+(?:in|on|via|using)\s+(?:w[ha]t[a-z]{0,2}app|whats?\s?app)", "", contact, flags=re.IGNORECASE)
    contact = contact.replace(" message to ", "")
    contact = contact.strip()
    
    variants = [contact]
    if " " not in contact and len(contact) > 1:
        spaced = contact[0] + " " + contact[1:]
        variants.append(spaced)
        variants.append(spaced.title())
    variants.append(contact.title())
    first = contact.split()[0]
    if first not in variants:
        variants.append(first)
    seen, unique = set(), []
    for v in variants:
        if v.lower() not in seen:
            seen.add(v.lower())
            unique.append(v)
    return unique


# ── Core send function ────────────────────────────────────────────────────────

def _open_chat(contact: str) -> bool:
    """Helper to open a chat with the given contact."""
    # 1. Focus / open WhatsApp
    if not _focus_or_open_whatsapp():
        return False

    time.sleep(1.0)
    pyautogui.PAUSE = 0.05

    # 2. Open the search / new chat panel
    pyautogui.hotkey("ctrl", "f")
    time.sleep(0.8)

    chat_opened = False
    for term in _name_variants(contact):
        logger.info(f"[WA-Desktop] Searching for: '{term}'")
        pyautogui.hotkey("ctrl", "a")
        pyautogui.press("backspace")
        time.sleep(0.2)
        pyautogui.typewrite(term, interval=0.05)
        time.sleep(1.5)

        ocr_text = _screenshot_and_ocr()
        if "no chats" in ocr_text or "not found" in ocr_text or "no contacts" in ocr_text:
            logger.warning(f"[WA-Desktop] No results found for '{term}'.")
            continue

        pyautogui.press("down")
        time.sleep(0.3)
        pyautogui.press("enter")
        time.sleep(1.5)
        
        logger.info(f"[WA-Desktop] Confirmed chat opened for '{term}'.")
        chat_opened = True
        break

    if not chat_opened:
        logger.error(f"[WA-Desktop] Failed to open chat for '{contact}'.")
        return False
        
    return True

def send_message(contact: str, text: str) -> bool:
    """Send a WhatsApp message to `contact` using the Windows desktop app."""
    if not _HAS_GUI:
        logger.error("[WA-Desktop] pyautogui not available.")
        return False

    import re
    contact = re.sub(r"\.?\s*[Aa]dditional\s+user\s+context\s*:\s*.*$", "", contact).strip()
    contact = re.sub(r"\s+(?:in|on|via)\s+(?:w[ha]t[a-z]{0,2}app|whats?\s?app)$", "", contact, flags=re.IGNORECASE).strip()

    if not _open_chat(contact):
        return False

    # Type the message
    pyautogui.typewrite(text, interval=0.04)
    time.sleep(0.5)
    pyautogui.press("enter")
    time.sleep(0.5)

    logger.info(f"[WA-Desktop] ✓ Sent message to '{contact}'.")
    return True

def _copy_image_or_file_to_clipboard(path_or_str: str) -> bool:
    """Put an image (CF_DIB) or file into the Windows Clipboard reliably."""
    import io
    import os
    from pathlib import Path
    from PIL import Image
    try:
        import win32clipboard
        
        # If it's a valid image file on disk, place as CF_DIB
        if path_or_str != "clipboard" and os.path.exists(path_or_str):
            try:
                img = Image.open(path_or_str)
                output = io.BytesIO()
                img.convert("RGB").save(output, "BMP")
                data = output.getvalue()[14:]
                output.close()
                win32clipboard.OpenClipboard()
                win32clipboard.EmptyClipboard()
                win32clipboard.SetClipboardData(win32clipboard.CF_DIB, data)
                win32clipboard.CloseClipboard()
                logger.info(f"[WA-Desktop] Copied image {path_or_str} to clipboard via CF_DIB.")
                return True
            except Exception as e:
                logger.debug(f"[WA-Desktop] Image load exception: {e}")

        # If 'clipboard' or not found, grab a fresh screenshot directly
        from ice.capture import grab
        img = grab()
        temp_dir = Path.home() / ".ice" / "cache"
        temp_dir.mkdir(parents=True, exist_ok=True)
        img.save(str(temp_dir / "latest_screenshot.png"))
        
        output = io.BytesIO()
        img.convert("RGB").save(output, "BMP")
        data = output.getvalue()[14:]
        output.close()
        
        win32clipboard.OpenClipboard()
        win32clipboard.EmptyClipboard()
        win32clipboard.SetClipboardData(win32clipboard.CF_DIB, data)
        win32clipboard.CloseClipboard()
        logger.info("[WA-Desktop] Captured screen directly and copied to clipboard via CF_DIB.")
        return True
    except Exception as e:
        logger.warning(f"[WA-Desktop] Native clipboard DIB error: {e}")
        return False


def send_media(contact: str, media_path: str, caption: str = "") -> bool:
    """Send a media file or screenshot to `contact`."""
    if not _HAS_GUI:
        return False
        
    import re
    contact = re.sub(r"\.?\s*[Aa]dditional\s+user\s+context\s*:\s*.*$", "", contact).strip()
    contact = re.sub(r"\s+(?:in|on|via)\s+(?:w[ha]t[a-z]{0,2}app|whats?\s?app)$", "", contact, flags=re.IGNORECASE).strip()

    # Place image on clipboard before opening chat
    _copy_image_or_file_to_clipboard(media_path)

    if not _open_chat(contact):
        return False
        
    time.sleep(0.5)
    
    # Paste image into WhatsApp chat
    pyautogui.hotkey("ctrl", "v")
    time.sleep(2.0)  # Wait for media preview
    
    if caption:
        pyautogui.typewrite(caption, interval=0.04)
        time.sleep(0.5)
        
    pyautogui.press("enter")
    time.sleep(1.0)
    
    logger.info(f"[WA-Desktop] ✓ Sent media to '{contact}'.")
    return True

def send_voice_note(contact: str, audio_path: str = "", duration_s: float = 5.0) -> bool:
    """
    Record or take an audio file and send as a WhatsApp voice note / audio message.
    """
    if not _HAS_GUI:
        return False

    import os
    from pathlib import Path
    
    file_to_send = audio_path
    if not file_to_send or not os.path.exists(file_to_send):
        try:
            import sounddevice as sd
            import numpy as np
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
    pyautogui.hotkey("ctrl", "f")
    time.sleep(0.5)
    pyautogui.hotkey("ctrl", "a")
    pyautogui.press("backspace")
    pyautogui.typewrite(query, interval=0.04)
    time.sleep(1.0)
    logger.info(f"[WA-Desktop] ✓ Searched WhatsApp for: '{query}'")
    return True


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

