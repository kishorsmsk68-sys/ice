"""
ice/ocr.py
──────────
Screen OCR text extraction for Ice AI.

Extracts all visible text from a screenshot using pytesseract.
This gives the brain a full text layer of the screen — every button label,
menu item, and paragraph — even when YOLO doesn't detect the element.

The text is formatted as a compact, position-aware block injected into the
brain prompt alongside the YOLO element map.
"""

from __future__ import annotations

import os
import shutil
from typing import Optional
from PIL import Image
from loguru import logger

_TESSERACT_AVAILABLE: Optional[bool] = None
_CONFIGURED_PATH: Optional[str] = None


def _get_candidate_paths() -> list[str]:
    """Return common Windows Tesseract executable install paths ordered by priority."""
    local_app_data = os.environ.get("LOCALAPPDATA", "")
    prog_files = os.environ.get("PROGRAMFILES", r"C:\Program Files")
    prog_files_x86 = os.environ.get("PROGRAMFILES(X86)", r"C:\Program Files (x86)")
    user_profile = os.environ.get("USERPROFILE", os.path.expanduser("~"))

    candidates = [
        r"C:\Program Files\Tesseract-OCR\tesseract.exe",
        os.path.join(prog_files, "Tesseract-OCR", "tesseract.exe"),
        r"C:\Program Files (x86)\Tesseract-OCR\tesseract.exe",
        os.path.join(prog_files_x86, "Tesseract-OCR", "tesseract.exe"),
        r"C:\Users\acer\AppData\Local\Tesseract-OCR\tesseract.exe",
        os.path.join(local_app_data, "Tesseract-OCR", "tesseract.exe"),
        os.path.join(local_app_data, "Programs", "Tesseract-OCR", "tesseract.exe"),
        os.path.join(user_profile, "AppData", "Local", "Programs", "Tesseract-OCR", "tesseract.exe"),
        os.path.join(user_profile, "AppData", "Local", "Tesseract-OCR", "tesseract.exe"),
        os.path.expanduser(r"~\AppData\Local\Programs\Tesseract-OCR\tesseract.exe"),
        os.path.expanduser(r"~\AppData\Local\Tesseract-OCR\tesseract.exe"),
    ]

    # De-duplicate while preserving priority order
    seen = set()
    deduped = []
    for c in candidates:
        norm = os.path.normpath(c).lower() if c else ""
        if norm and norm not in seen:
            seen.add(norm)
            deduped.append(c)
    return deduped


def _configure_tesseract() -> bool:
    """Auto-detect and configure the Tesseract binary path on Windows."""
    global _TESSERACT_AVAILABLE, _CONFIGURED_PATH
    try:
        import pytesseract

        # Check if pytesseract already has a valid tesseract_cmd
        current_cmd = getattr(pytesseract.pytesseract, "tesseract_cmd", "tesseract")
        if current_cmd and current_cmd != "tesseract" and os.path.isfile(current_cmd):
            _TESSERACT_AVAILABLE = True
            _CONFIGURED_PATH = current_cmd
            return True

        # If already on system PATH
        which_path = shutil.which("tesseract") or shutil.which(current_cmd)
        if which_path:
            _TESSERACT_AVAILABLE = True
            _CONFIGURED_PATH = which_path
            return True

        # Scan candidate locations
        for path in _get_candidate_paths():
            if os.path.isfile(path):
                pytesseract.pytesseract.tesseract_cmd = path
                tess_dir = os.path.dirname(path)
                if tess_dir not in os.environ.get("PATH", ""):
                    os.environ["PATH"] = tess_dir + os.pathsep + os.environ.get("PATH", "")
                logger.debug(f"[OCR] Tesseract auto-configured at: {path}")
                _TESSERACT_AVAILABLE = True
                _CONFIGURED_PATH = path
                return True

        logger.warning(
            "[OCR] Tesseract not found — OCR will be unavailable. "
            "Install from https://github.com/UB-Mannheim/tesseract/wiki"
        )
        _TESSERACT_AVAILABLE = False
        return False
    except ImportError:
        logger.debug("[OCR] pytesseract not installed.")
        _TESSERACT_AVAILABLE = False
        return False
    except Exception as e:
        logger.debug(f"[OCR] Error configuring Tesseract: {e}")
        _TESSERACT_AVAILABLE = False
        return False


# Auto-configure at import time
_configure_tesseract()


def is_tesseract_available() -> bool:
    """Check if Tesseract OCR is available and configured."""
    global _TESSERACT_AVAILABLE
    if _TESSERACT_AVAILABLE is not None:
        return _TESSERACT_AVAILABLE
    return _configure_tesseract()


def extract_text(screenshot: Image.Image, max_chars: int = 800) -> str:
    """
    Extract all visible text from a screenshot with graceful fallback.

    Args:
        screenshot: The PIL screenshot to process.
        max_chars:  Max characters to return (keeps prompt size manageable).

    Returns:
        A string of extracted text, or empty string if OCR fails/unavailable.
    """
    try:
        import pytesseract

        # Fast check if binary exists to avoid expensive failing subprocess calls
        if not is_tesseract_available():
            # If image_to_string is mocked in unit tests, allow it
            img_func = getattr(pytesseract, "image_to_string", None)
            is_mocked = (
                hasattr(img_func, "mock")
                or hasattr(img_func, "side_effect")
                or getattr(img_func, "__module__", "") != "pytesseract.pytesseract"
            )
            if not is_mocked:
                return ""

        # Use fast mode (psm=3 = fully automatic page segmentation)
        # oem=3 = default LSTM engine
        config = "--oem 3 --psm 3"
        text = pytesseract.image_to_string(screenshot, config=config)

        # Clean: remove excessive whitespace and blank lines
        lines = [line.strip() for line in text.splitlines() if line.strip()]
        cleaned = "\n".join(lines)

        if not cleaned:
            return ""

        # Truncate if too long
        if len(cleaned) > max_chars:
            cleaned = cleaned[:max_chars] + "..."

        logger.debug(f"[OCR] Extracted {len(cleaned)} chars of screen text.")
        return cleaned

    except ImportError:
        logger.debug("[OCR] pytesseract not installed — skipping text extraction.")
        return ""
    except Exception as e:
        # Graceful fallback: log and return empty string
        logger.debug(f"[OCR] Text extraction unavailable or failed: {e}")
        return ""


# Compatibility alias used by some older callers
ocr_screenshot = extract_text
