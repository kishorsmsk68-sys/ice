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
from PIL import Image
from loguru import logger


def _configure_tesseract() -> None:
    """Auto-detect and configure the Tesseract binary path on Windows."""
    try:
        import pytesseract
        # If already on PATH, we're good
        if shutil.which("tesseract"):
            return
        # Common Windows install locations (ordered by priority)
        candidates = [
            r"C:\Program Files\Tesseract-OCR\tesseract.exe",
            r"C:\Program Files (x86)\Tesseract-OCR\tesseract.exe",
            os.path.expanduser(r"~\AppData\Local\Programs\Tesseract-OCR\tesseract.exe"),
            os.path.expanduser(r"~\AppData\Local\Tesseract-OCR\tesseract.exe"),
        ]
        for path in candidates:
            if os.path.isfile(path):
                pytesseract.pytesseract.tesseract_cmd = path
                # Also inject into PATH so subprocess calls work
                tess_dir = os.path.dirname(path)
                if tess_dir not in os.environ.get("PATH", ""):
                    os.environ["PATH"] = tess_dir + os.pathsep + os.environ.get("PATH", "")
                logger.debug(f"[OCR] Tesseract auto-configured at: {path}")
                return
        logger.warning("[OCR] Tesseract not found — OCR will be unavailable. Install from https://github.com/UB-Mannheim/tesseract/wiki")
    except ImportError:
        pass


# Auto-configure at import time
_configure_tesseract()


def extract_text(screenshot: Image.Image, max_chars: int = 800) -> str:
    """
    Extract all visible text from a screenshot.

    Args:
        screenshot: The PIL screenshot to process.
        max_chars:  Max characters to return (keeps prompt size manageable).

    Returns:
        A string of extracted text, or empty string if OCR fails/unavailable.
    """
    try:
        import pytesseract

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
        logger.debug(f"[OCR] Text extraction failed: {e}")
        return ""


# Compatibility alias used by some older callers
ocr_screenshot = extract_text
