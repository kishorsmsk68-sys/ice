"""
ice/face_recognition_server.py
──────────────────────────────
Background face recognition service for Ice AI.

Processes webcam frames sent from the web dashboard, matches them against
reference photos in D:/ice/faces/<name>/, and returns the identified user.

Uses DeepFace with the ArcFace model for accurate, fast face recognition.
Falls back gracefully if no faces directory exists or no match is found.
"""

from __future__ import annotations

import base64
import io
import json
import os
import threading
import time
from pathlib import Path
from typing import Optional

import numpy as np
from loguru import logger

# ── Config ────────────────────────────────────────────────────────────────────
FACES_DIR = Path("D:/ice/faces")
RECOGNITION_INTERVAL = 4.0          # seconds between recognition attempts
CONFIDENCE_THRESHOLD = 0.68         # cosine similarity threshold (DeepFace)
MODEL_NAME = "ArcFace"              # fast + accurate
DETECTOR = "opencv"                 # fastest detector
UNKNOWN_LABEL = "unknown"


# ── Internal state ────────────────────────────────────────────────────────────
_current_user: Optional[str] = None
_last_recognized_at: float = 0.0
_lock = threading.Lock()
_deepface_ready = threading.Event()
_DeepFace = None   # lazy import to avoid slow startup


def _lazy_load_deepface():
    """Load DeepFace in a background thread to avoid blocking startup."""
    global _DeepFace
    try:
        from deepface import DeepFace as _DF
        _DeepFace = _DF
        _deepface_ready.set()
        logger.success("[FaceRec] DeepFace loaded successfully ✓")
    except Exception as exc:
        logger.error(f"[FaceRec] Failed to load DeepFace: {exc}")
        _deepface_ready.set()  # release the gate even on failure


def _start_loader():
    t = threading.Thread(target=_lazy_load_deepface, daemon=True, name="deepface-loader")
    t.start()


# ── Public API ─────────────────────────────────────────────────────────────────

def get_current_user() -> Optional[str]:
    """Return the name of the currently detected user, or None."""
    with _lock:
        return _current_user


def set_current_user(name: Optional[str]):
    """Manually override the detected user (used by tests)."""
    global _current_user
    with _lock:
        _current_user = name


def process_frame(image_b64: str) -> dict:
    """
    Process a base64-encoded JPEG/PNG webcam frame.
    Returns a dict: { "user": str|None, "confidence": float, "error": str|None }
    """
    global _current_user, _last_recognized_at

    # Rate limiting — only process every RECOGNITION_INTERVAL seconds
    now = time.time()
    with _lock:
        last = _last_recognized_at
    if now - last < RECOGNITION_INTERVAL:
        return {"user": _current_user, "confidence": 0.0, "cached": True}

    if not _deepface_ready.is_set():
        return {"user": None, "confidence": 0.0, "error": "Loading face recognition engine…"}

    if _DeepFace is None:
        return {"user": None, "confidence": 0.0, "error": "DeepFace unavailable"}

    if not FACES_DIR.exists():
        return {"user": None, "confidence": 0.0, "error": "No faces directory"}

    try:
        # Decode base64 → numpy array
        header, _, data = image_b64.partition(",")
        raw = base64.b64decode(data if data else image_b64)
        from PIL import Image
        img = Image.open(io.BytesIO(raw)).convert("RGB")
        img_array = np.array(img)

        # Try each known person's folder
        best_name: Optional[str] = None
        best_score = float("inf")   # lower distance = better match

        for person_dir in sorted(FACES_DIR.iterdir()):
            if not person_dir.is_dir():
                continue
            name = person_dir.name.lower()
            ref_images = list(person_dir.glob("*.[jpJP][npNP][geGE]*")) + \
                         list(person_dir.glob("*.png")) + \
                         list(person_dir.glob("*.PNG"))
            if not ref_images:
                continue

            for ref_path in ref_images:
                try:
                    result = _DeepFace.verify(
                        img1_path=img_array,
                        img2_path=str(ref_path),
                        model_name=MODEL_NAME,
                        detector_backend=DETECTOR,
                        enforce_detection=False,
                        silent=True,
                    )
                    dist = float(result.get("distance", 999.0))
                    verified = result.get("verified", False)
                    if verified and dist < best_score:
                        best_score = dist
                        best_name = name
                except Exception as ve:
                    logger.debug(f"[FaceRec] verify error for {name}: {ve}")
                    continue

        # Compute a rough confidence score from distance
        confidence = max(0.0, round(1.0 - best_score, 2)) if best_name else 0.0
        detected_user = best_name if best_name else None

        with _lock:
            _current_user = detected_user
            _last_recognized_at = now

        if detected_user:
            logger.info(f"[FaceRec] Recognized: {detected_user} (confidence={confidence})")
        else:
            logger.debug("[FaceRec] No match found in this frame")

        return {"user": detected_user, "confidence": confidence, "error": None}

    except Exception as exc:
        logger.warning(f"[FaceRec] Frame processing error: {exc}")
        return {"user": None, "confidence": 0.0, "error": str(exc)}


# Start loading DeepFace immediately when this module is imported
_start_loader()
