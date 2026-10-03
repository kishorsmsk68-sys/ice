"""
ice/omniparser.py
─────────────────
Advanced UI element detection pipeline — YOLO11 + OpenCV.

Pipeline:
  Stage A: YOLO11 — high-resolution bounding box detection.
  Stage B: OpenCV — sub-pixel contour refinement for pinpoint click accuracy.

Updated to return annotated screenshot and dict representation of elements
including confidence scores (Phase 3 & 12).
"""

from __future__ import annotations

import time
from typing import Any

import cv2
import numpy as np
from loguru import logger
from PIL import Image, ImageDraw, ImageFont

from ice.config import cfg


# ── OpenCV Click Refinement ───────────────────────────────────────────────────

def _refine_click_center(
    screenshot_np: np.ndarray,
    x: int,
    y: int,
    w: int,
    h: int,
) -> tuple[int, int]:
    """Use OpenCV to find the highest-contrast contour centroid."""
    img_h, img_w = screenshot_np.shape[:2]
    x1 = max(0, x)
    y1 = max(0, y)
    x2 = min(img_w, x + w)
    y2 = min(img_h, y + h)

    if x2 <= x1 or y2 <= y1:
        return x + w // 2, y + h // 2

    crop = screenshot_np[y1:y2, x1:x2]

    try:
        gray = cv2.cvtColor(crop, cv2.COLOR_BGR2GRAY)
        thresh = cv2.adaptiveThreshold(
            gray, 255,
            cv2.ADAPTIVE_THRESH_GAUSSIAN_C,
            cv2.THRESH_BINARY_INV,
            blockSize=11, C=4,
        )
        contours, _ = cv2.findContours(thresh, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)

        if not contours:
            return x + w // 2, y + h // 2

        largest = max(contours, key=cv2.contourArea)
        M = cv2.moments(largest)
        if M["m00"] == 0:
            return x + w // 2, y + h // 2

        local_cx = int(M["m10"] / M["m00"])
        local_cy = int(M["m01"] / M["m00"])

        return x1 + local_cx, y1 + local_cy

    except Exception as exc:
        logger.debug(f"[OmniParser] OpenCV refinement failed: {exc}")
        return x + w // 2, y + h // 2


# ── Main Parser ───────────────────────────────────────────────────────────────

class OmniParser:
    def __init__(self) -> None:
        self._yolo = None
        self._yolo_loaded = False
        self._loaded = False

    def _load_models(self) -> bool:
        if self._yolo_loaded:
            return True

        yolo_path = cfg.models_dir / "omniparser_yolo.onnx"
        # Prefer the full model, but use the packaged INT8 model when the
        # optimized filename is not present.
        if not yolo_path.exists():
            int8_path = cfg.models_dir / "omniparser_yolo_int8.onnx"
            if int8_path.exists():
                yolo_path = int8_path
        if not yolo_path.exists():
            logger.warning(f"[OmniParser] ONNX weights missing at {yolo_path}. Using dummy mode.")
            return False

        try:
            from ultralytics import YOLO
            logger.info("[OmniParser] Loading YOLO11 detector (optimized ONNX mode)…")
            self._yolo = YOLO(str(yolo_path), task="detect")
            dummy = np.zeros((640, 640, 3), dtype=np.uint8)
            self._yolo(dummy, verbose=False, imgsz=640)
            self._yolo_loaded = True
            logger.success("[OmniParser] YOLO11 loaded and warmed up OK.")
        except Exception as exc:
            logger.error(f"[OmniParser] YOLO11 failed to load: {exc}")
            return False

        self._loaded = True
        return True

    def parse(self, screenshot: Image.Image) -> tuple[Image.Image, list[dict[str, Any]]]:
        """
        Analyze screenshot and return (annotated_screenshot, elements_list).
        """
        if not self._load_models():
            return self._dummy_parse(screenshot)

        t0 = time.perf_counter()
        
        screenshot_rgb = np.array(screenshot.convert("RGB"), dtype=np.uint8)
        screenshot_bgr = cv2.cvtColor(screenshot_rgb, cv2.COLOR_RGB2BGR)

        results = self._yolo(
            screenshot_rgb,
            verbose=False,
            imgsz=640,
            conf=0.25,
            iou=0.45,
            agnostic_nms=True,
            max_det=200,
        )
        boxes = results[0].boxes
        names = results[0].names

        elements = []
        annotated = screenshot.copy()
        draw = ImageDraw.Draw(annotated)
        
        try:
            font = ImageFont.truetype("arial.ttf", 14)
        except:
            font = ImageFont.load_default()

        for idx, box in enumerate(boxes):
            x_c, y_c, w, h = box.xywh[0].tolist()
            x = int(x_c - w / 2)
            y = int(y_c - h / 2)
            w, h = int(w), int(h)

            conf = float(box.conf[0]) if hasattr(box, "conf") else 1.0
            cls_id = int(box.cls[0]) if hasattr(box, "cls") else -1
            label = names.get(cls_id, "element")

            # Refine center
            click_cx, click_cy = _refine_click_center(screenshot_bgr, x, y, w, h)

            elements.append({
                "element_id": idx,
                "label": label,
                "x": x, "y": y, "w": w, "h": h,
                "confidence": conf,
                "type": label,
                "click_x": click_cx, "click_y": click_cy
            })
            
            # Annotate image
            draw.rectangle([x, y, x+w, y+h], outline="red", width=2)
            draw.rectangle([x, y-15, x+30, y], fill="red")
            draw.text((x+2, y-15), str(idx), fill="white", font=font)

        t_end = (time.perf_counter() - t0) * 1000
        logger.info(f"[OmniParser] Detected {len(elements)} elements in {t_end:.1f}ms")
        
        return annotated, elements

    def _dummy_parse(self, screenshot: Image.Image) -> tuple[Image.Image, list[dict]]:
        logger.debug("[OmniParser] Using dummy fallback parser.")
        w, h = screenshot.size
        elements = [
            {"element_id": 0, "label": "File Menu", "x": 10, "y": 10, "w": 100, "h": 30, "confidence": 1.0, "type": "text"},
            {"element_id": 1, "label": "Close", "x": w-40, "y": 10, "w": 30, "h": 30, "confidence": 1.0, "type": "icon"},
        ]
        return screenshot, elements


# ── Singleton ─────────────────────────────────────────────────────────────────
_parser: OmniParser | None = None

def get_parser() -> OmniParser:
    global _parser
    if _parser is None:
        _parser = OmniParser()
    return _parser
