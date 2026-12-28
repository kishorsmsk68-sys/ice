"""Optional MediaPipe hand-landmark producer for Ice gesture control.

The module is intentionally optional. Ice can run without a camera or
MediaPipe; when installed, this producer emits the payload consumed by
``gesture_controller.process_gesture``.
"""

from __future__ import annotations

import math
import time
from typing import Callable

from loguru import logger


def _distance(a, b) -> float:
    return math.hypot(a.x - b.x, a.y - b.y)


class MediaPipeGestureSource:
    """Read webcam landmarks and forward normalized gesture payloads."""

    def __init__(
        self,
        camera_index: int = 0,
        max_hands: int = 2,
        confidence: float = 0.65,
        max_fps: float = 15.0,
        orbit_action: str = "middle_drag",
    ):
        self.camera_index = camera_index
        self.max_hands = max_hands
        self.confidence = confidence
        self.max_fps = max(5.0, min(30.0, max_fps))
        self.orbit_action = orbit_action

    def run(
        self,
        on_payload: Callable[[dict], None],
        stop_check: Callable[[], bool] | None = None,
        on_objects: Callable[[list[dict]], None] | None = None,
    ) -> None:
        try:
            import cv2
            import mediapipe as mp
        except ImportError as exc:
            raise RuntimeError("Install the optional gesture dependencies: pip install -e .[gesture]") from exc

        # DirectShow is the most reliable Windows backend, but some webcams
        # expose only through the default backend. Try both before failing.
        cap = cv2.VideoCapture(self.camera_index, cv2.CAP_DSHOW)
        if not cap.isOpened():
            cap.release()
            logger.warning(f"[Gesture] DirectShow could not open camera {self.camera_index}; trying default backend.")
            cap = cv2.VideoCapture(self.camera_index)
        if not cap.isOpened():
            raise RuntimeError(f"Cannot open gesture camera {self.camera_index}")
        cap.set(cv2.CAP_PROP_FRAME_WIDTH, 640)
        cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)
        logger.info(f"[Gesture] Camera {self.camera_index} opened at 640x480 capture mode.")
        try:
            if hasattr(mp, "solutions"):
                self._run_legacy(mp, cap, on_payload, stop_check)
            else:
                self._run_tasks(mp, cap, on_payload, stop_check, on_objects)
        finally:
            cap.release()

    @staticmethod
    def _payload(landmark_sets: list, orbit_action: str = "middle_drag") -> dict:
        payload = {"hands": [], "settings": {"smoothing": 0.72, "sensitivity": 1.35, "activeArea": 0.72, "orbitAction": orbit_action}}
        for landmarks in landmark_sets:
            index_tip = landmarks[8]
            index_pip = landmarks[6]
            thumb_tip = landmarks[4]
            wrist = landmarks[0]
            middle_mcp = landmarks[9]

            # Euclidean distance between index tip and thumb tip
            distance = _distance(index_tip, thumb_tip)
            
            # Scale-invariant normalization: hand scale is wrist-to-middle MCP distance
            hand_scale = max(0.05, _distance(wrist, middle_mcp))
            pinch_ratio = distance / hand_scale
            is_pinching = (pinch_ratio < 0.28) or (distance < 0.055)

            # Anti-jitter tracking point: blend index tip (75%) and index PIP (25%)
            # This eliminates the sudden cursor jump when index finger curls to touch thumb.
            track_x = 0.75 * index_tip.x + 0.25 * index_pip.x
            track_y = 0.75 * index_tip.y + 0.25 * index_pip.y

            # Finger extension checks (comparing tip y to PIP joint y)
            index_up = landmarks[8].y < landmarks[6].y
            middle_up = landmarks[12].y < landmarks[10].y
            ring_up = landmarks[16].y < landmarks[14].y
            pinky_up = landmarks[20].y < landmarks[18].y

            index_down = landmarks[8].y > landmarks[6].y
            middle_down = landmarks[12].y > landmarks[10].y
            ring_down = landmarks[16].y > landmarks[14].y
            pinky_down = landmarks[20].y > landmarks[18].y

            # Fist / Grab gesture: all four fingers curled down (Standard 3D grab & orbit)
            is_fist = index_down and middle_down and ring_down and pinky_down
            # Open palm gesture: all four fingers extended up
            is_open_palm = index_up and middle_up and ring_up and pinky_up and not is_pinching
            # Two-finger scroll: Index and Middle up, Ring and Pinky down
            is_scroll = index_up and middle_up and ring_down and pinky_down and not is_pinching

            # Determine gesture mode
            if is_fist or is_open_palm:
                gesture_type = "orbit"
            elif is_scroll:
                gesture_type = "scroll"
            else:
                gesture_type = "pointer"

            scroll_y = (landmarks[8].y + landmarks[12].y) / 2.0
            # Stable palm center (wrist + index MCP + pinky MCP)
            palm_x = (landmarks[0].x + landmarks[5].x + landmarks[17].x) / 3.0
            palm_y = (landmarks[0].y + landmarks[5].y + landmarks[17].y) / 3.0

            payload["hands"].append({
                "x": track_x,
                "y": track_y,
                "raw_x": index_tip.x,
                "raw_y": index_tip.y,
                "palm_x": palm_x,
                "palm_y": palm_y,
                "pinchDist": distance,
                "pinchRatio": pinch_ratio,
                "handScale": hand_scale,
                "isPinching": is_pinching,
                "isFist": is_fist,
                "isOpenPalm": is_open_palm,
                "gesture": gesture_type,
                "scrollY": scroll_y,
            })
        return payload

    def _run_legacy(self, mp, cap, on_payload, stop_check) -> None:
        import cv2
        hands_api = mp.solutions.hands
        frame_period = 1.0 / self.max_fps
        with hands_api.Hands(
            static_image_mode=False,
            max_num_hands=self.max_hands,
            model_complexity=0,
            min_detection_confidence=self.confidence,
            min_tracking_confidence=self.confidence,
        ) as hands:
            while not stop_check or not stop_check():
                frame_started = time.monotonic()
                ok, frame = cap.read()
                if not ok:
                    time.sleep(0.02); continue
                frame_rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
                result = hands.process(frame_rgb)
                on_payload(self._payload([x.landmark for x in result.multi_hand_landmarks or []], self.orbit_action))
                remaining = frame_period - (time.monotonic() - frame_started)
                if remaining > 0:
                    time.sleep(remaining)

    @staticmethod
    def _object_payload(result, frame_width: int, frame_height: int) -> list[dict]:
        objects: list[dict] = []
        for detection in result.detections or []:
            category = (detection.categories or [None])[0]
            if category is None:
                continue
            box = detection.bounding_box
            objects.append({
                "label": str(category.category_name or category.display_name or "object"),
                "score": round(float(category.score or 0.0), 3),
                "x": round(max(0.0, box.origin_x / frame_width), 4),
                "y": round(max(0.0, box.origin_y / frame_height), 4),
                "w": round(max(0.0, box.width / frame_width), 4),
                "h": round(max(0.0, box.height / frame_height), 4),
            })
        return objects

    def _run_tasks(self, mp, cap, on_payload, stop_check, on_objects=None) -> None:
        """Support MediaPipe 1.x, where the legacy ``solutions`` API is removed."""
        import cv2
        from mediapipe.tasks.python import vision
        from mediapipe.tasks.python.core.base_options import BaseOptions
        from ice.config import cfg

        model_path = cfg.gesture.model_path
        if not model_path.exists():
            raise RuntimeError(f"MediaPipe hand model not found: {model_path}")
        logger.info(f"[Gesture] Using MediaPipe Tasks hand model: {model_path}")
        logger.info(f"[Gesture] Camera inference capped at {self.max_fps:.0f} FPS.")
        options = vision.HandLandmarkerOptions(
            base_options=BaseOptions(model_asset_path=str(model_path)),
            running_mode=vision.RunningMode.VIDEO,
            num_hands=self.max_hands,
            min_hand_detection_confidence=self.confidence,
            min_hand_presence_confidence=self.confidence,
            min_tracking_confidence=self.confidence,
        )
        object_detector = None
        if on_objects and cfg.object_detection.enabled:
            object_model = cfg.object_detection.model_path
            if object_model.exists():
                try:
                    object_options = vision.ObjectDetectorOptions(
                        base_options=BaseOptions(model_asset_path=str(object_model)),
                        running_mode=vision.RunningMode.VIDEO,
                        max_results=cfg.object_detection.max_results,
                        score_threshold=cfg.object_detection.score_threshold,
                    )
                    object_detector = vision.ObjectDetector.create_from_options(object_options)
                    logger.success("[ObjectDetection] Camera object detector is active.")
                except Exception as exc:
                    logger.warning(f"[ObjectDetection] Could not load detector: {exc}")
            else:
                logger.warning(f"[ObjectDetection] Model not found: {object_model}")
        timestamp_ms = 0
        next_object_detection = 0.0
        frame_period = 1.0 / self.max_fps
        try:
            with vision.HandLandmarker.create_from_options(options) as detector:
                logger.success("[Gesture] Camera hand tracking is active.")
                had_hands = False
                while not stop_check or not stop_check():
                    frame_started = time.monotonic()
                    ok, frame = cap.read()
                    if not ok:
                        time.sleep(0.02); continue
                    frame_rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
                    image = mp.Image(image_format=mp.ImageFormat.SRGB, data=frame_rgb)
                    result = detector.detect_for_video(image, timestamp_ms)
                    landmarks = result.hand_landmarks or []
                    has_hands = bool(landmarks)
                    if has_hands != had_hands:
                        logger.info("[Gesture] Hand detected." if has_hands else "[Gesture] No hand detected.")
                        had_hands = has_hands
                    on_payload(self._payload(landmarks, self.orbit_action))

                    now = time.monotonic()
                    if object_detector and on_objects and now >= next_object_detection:
                        try:
                            object_result = object_detector.detect_for_video(image, timestamp_ms)
                            on_objects(self._object_payload(object_result, frame.shape[1], frame.shape[0]))
                        except Exception as exc:
                            logger.warning(f"[ObjectDetection] Frame detection failed; continuing gestures: {exc}")
                            object_detector.close()
                            object_detector = None
                        next_object_detection = now + max(0.1, cfg.object_detection.interval_s)
                    timestamp_ms += 33
                    remaining = frame_period - (time.monotonic() - frame_started)
                    if remaining > 0:
                        time.sleep(remaining)
        finally:
            if object_detector is not None:
                object_detector.close()


def run_gesture_cursor(
    on_payload: Callable[[dict], None],
    stop_check: Callable[[], bool] | None = None,
    on_objects: Callable[[list[dict]], None] | None = None,
) -> None:
    """Convenience entry point for a MediaPipe -> Ice cursor session."""
    MediaPipeGestureSource().run(on_payload, stop_check, on_objects)


def run_configured_gesture_cursor(
    on_payload: Callable[[dict], None],
    stop_check: Callable[[], bool] | None = None,
    on_objects: Callable[[list[dict]], None] | None = None,
) -> None:
    """Run the camera source using Ice's central configuration."""
    from ice.config import cfg
    MediaPipeGestureSource(
        camera_index=cfg.gesture.camera_index,
        max_hands=cfg.gesture.max_hands,
        confidence=cfg.gesture.confidence,
        max_fps=cfg.gesture.max_fps,
        orbit_action=cfg.gesture.orbit_action,
    ).run(on_payload, stop_check, on_objects)


def main() -> None:
    """Run the optional camera gesture cursor until Ctrl+C."""
    from ice.gesture_controller import process_gesture

    try:
        run_configured_gesture_cursor(process_gesture)
    except KeyboardInterrupt:
        logger.info("[Gesture] Camera gesture session stopped.")
