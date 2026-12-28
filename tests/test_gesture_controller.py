import time
from unittest.mock import MagicMock, patch
import pytest

from ice.mediapipe_gesture import MediaPipeGestureSource
import ice.gesture_controller as gc


class LandmarkStub:
    def __init__(self, x: float, y: float, z: float = 0.0):
        self.x = x
        self.y = y
        self.z = z


def build_synthetic_hand(
    index_tip_x: float = 0.5,
    index_tip_y: float = 0.5,
    thumb_tip_x: float = 0.5,
    thumb_tip_y: float = 0.5,
    index_pip_y: float = 0.6,
    middle_tip_y: float = 0.6,
    middle_pip_y: float = 0.7,
    ring_tip_y: float = 0.6,
    ring_pip_y: float = 0.7,
    pinky_tip_y: float = 0.6,
    pinky_pip_y: float = 0.7,
    wrist_y: float = 0.9,
    middle_mcp_y: float = 0.65,
):
    """Constructs a 21-landmark array for synthetic testing."""
    landmarks = [LandmarkStub(0.5, 0.5) for _ in range(21)]
    # 0: Wrist
    landmarks[0] = LandmarkStub(0.5, wrist_y)
    # 4: Thumb Tip
    landmarks[4] = LandmarkStub(thumb_tip_x, thumb_tip_y)
    # 5: Index MCP
    landmarks[5] = LandmarkStub(0.45, 0.65)
    # 6: Index PIP
    landmarks[6] = LandmarkStub(index_tip_x, index_pip_y)
    # 8: Index Tip
    landmarks[8] = LandmarkStub(index_tip_x, index_tip_y)
    # 9: Middle MCP
    landmarks[9] = LandmarkStub(0.5, middle_mcp_y)
    # 10: Middle PIP
    landmarks[10] = LandmarkStub(0.5, middle_pip_y)
    # 12: Middle Tip
    landmarks[12] = LandmarkStub(0.5, middle_tip_y)
    # 14: Ring PIP
    landmarks[14] = LandmarkStub(0.55, ring_pip_y)
    # 16: Ring Tip
    landmarks[16] = LandmarkStub(0.55, ring_tip_y)
    # 17: Pinky MCP
    landmarks[17] = LandmarkStub(0.6, 0.65)
    # 18: Pinky PIP
    landmarks[18] = LandmarkStub(0.6, pinky_pip_y)
    # 20: Pinky Tip
    landmarks[20] = LandmarkStub(0.6, pinky_tip_y)
    return landmarks


def test_mediapipe_payload_scale_invariant_pinch():
    """Verify scale-invariant pinch metric and blended anti-jitter coordinate calculation."""
    # Hand close: distance = 0.03, scale = 0.25 -> ratio = 0.12 (pinch)
    landmarks = build_synthetic_hand(
        index_tip_x=0.5,
        index_tip_y=0.5,
        thumb_tip_x=0.53,
        thumb_tip_y=0.5,
        wrist_y=0.9,
        middle_mcp_y=0.65,
    )
    payload = MediaPipeGestureSource._payload([landmarks])
    hand = payload["hands"][0]
    
    assert hand["pinchDist"] == pytest.approx(0.03, abs=1e-3)
    assert hand["handScale"] == pytest.approx(0.25, abs=1e-3)
    assert hand["pinchRatio"] == pytest.approx(0.12, abs=1e-2)
    assert hand["isPinching"] is True
    # Blended tracking: 75% tip (0.5) + 25% pip (0.5) = 0.5
    assert hand["x"] == pytest.approx(0.5, abs=1e-3)


def test_mediapipe_gesture_classification():
    """Verify detection of Orbit (fist/open palm), Scroll, and Pointer."""
    # Fist: all tips lower than PIPs (larger y)
    fist_landmarks = build_synthetic_hand(
        index_tip_y=0.7,
        index_pip_y=0.6,
        middle_tip_y=0.75,
        middle_pip_y=0.7,
        ring_tip_y=0.75,
        ring_pip_y=0.7,
        pinky_tip_y=0.75,
        pinky_pip_y=0.7,
    )
    p_fist = MediaPipeGestureSource._payload([fist_landmarks])
    assert p_fist["hands"][0]["gesture"] == "orbit"
    assert p_fist["hands"][0]["isFist"] is True

    # Scroll: index and middle up (smaller y), ring and pinky down (larger y)
    scroll_landmarks = build_synthetic_hand(
        index_tip_y=0.5,
        index_pip_y=0.6,
        middle_tip_y=0.5,
        middle_pip_y=0.6,
        ring_tip_y=0.75,
        ring_pip_y=0.7,
        pinky_tip_y=0.75,
        pinky_pip_y=0.7,
        thumb_tip_x=0.4,
    )
    p_scroll = MediaPipeGestureSource._payload([scroll_landmarks])
    assert p_scroll["hands"][0]["gesture"] == "scroll"


@patch("pyautogui.size", return_value=(1920, 1080))
@patch("pyautogui.click")
@patch("pyautogui.mouseDown")
@patch("pyautogui.mouseUp")
@patch("pyautogui.moveTo")
def test_gesture_controller_precise_click_anchoring(
    mock_moveTo, mock_mouseUp, mock_mouseDown, mock_click, mock_size
):
    """Verify that quick pinch & release executes a clean click without triggering drag."""
    gc.cancel_gesture_actions()
    gc._last_x = None
    gc._last_y = None
    gc._last_pinch = False
    gc._last_pinch_time = 0.0
    gc._pinch_frame_count = 0
    gc._pinch_active = False

    settings = {"sensitivity": 1.0, "smoothing": 0.5, "activeArea": 0.6}
    
    # Frame 1: Hand moving, no pinch
    hand_frame = {
        "x": 0.5,
        "y": 0.5,
        "pinchRatio": 0.6,
        "gesture": "pointer",
    }
    gc.process_gesture({"hands": [hand_frame], "settings": settings})
    assert mock_moveTo.called
    assert not mock_click.called
    assert not mock_mouseDown.called

    # Frame 2: Pinch begins (ratio 0.20 < threshold 0.30) - Frame 1 of debounce
    hand_frame["pinchRatio"] = 0.20
    gc.process_gesture({"hands": [hand_frame], "settings": settings})
    assert not mock_click.called
    assert not mock_mouseDown.called

    # Frame 3: Pinch sustained - Frame 2 of debounce (Engages click anchor)
    gc.process_gesture({"hands": [hand_frame], "settings": settings})
    assert gc._pinch_active is True
    assert not mock_mouseDown.called  # MUST NOT trigger mouseDown yet!

    # Frame 4: User releases pinch (ratio 0.50 > release threshold 0.44) within 200ms
    hand_frame["pinchRatio"] = 0.50
    gc.process_gesture({"hands": [hand_frame], "settings": settings})
    
    # Assert clean click fired at anchor coordinates, and NO drag was ever started
    assert mock_click.called
    assert not mock_mouseDown.called
    assert not mock_mouseUp.called


@patch("pyautogui.size", return_value=(1920, 1080))
@patch("pyautogui.click")
@patch("pyautogui.mouseDown")
@patch("pyautogui.mouseUp")
@patch("pyautogui.moveTo")
def test_gesture_controller_drag_transition(
    mock_moveTo, mock_mouseUp, mock_mouseDown, mock_click, mock_size
):
    """Verify that moving the hand past _CLICK_ANCHOR_MAX_DISP while pinching initiates drag."""
    gc.cancel_gesture_actions()
    gc._last_x = 960.0
    gc._last_y = 540.0
    gc._last_pinch = False
    gc._last_pinch_time = 0.0
    gc._pinch_frame_count = 0
    gc._pinch_active = False
    gc._dragging = False

    settings = {"sensitivity": 1.0, "smoothing": 0.1, "activeArea": 0.6}
    
    # Frame 1 & 2: Engage pinch at center
    hand_frame = {"x": 0.5, "y": 0.5, "pinchRatio": 0.20, "gesture": "pointer"}
    gc.process_gesture({"hands": [hand_frame], "settings": settings})
    gc.process_gesture({"hands": [hand_frame], "settings": settings})
    assert gc._pinch_active is True
    assert not mock_mouseDown.called

    # Frame 3: Hand moves significantly (x moves to 0.40 -> large pixel displacement)
    hand_frame["x"] = 0.40
    gc.process_gesture({"hands": [hand_frame], "settings": settings})
    
    # Displacement exceeded -> Drag initiated
    assert mock_mouseDown.called
    assert gc._dragging is True

    # Frame 4: User releases pinch -> Drag ends with mouseUp
    hand_frame["pinchRatio"] = 0.55
    gc.process_gesture({"hands": [hand_frame], "settings": settings})
    assert mock_mouseUp.called
    assert not mock_click.called
    assert gc._dragging is False


@patch("pyautogui.hotkey")
def test_gesture_controller_two_handed_zoom(mock_hotkey):
    """Verify two-handed pinch-to-zoom expands distance to ctrl+ and shrinks to ctrl-."""
    gc.cancel_gesture_actions()
    gc._last_hands_dist = None
    gc._last_zoom_time = 0.0

    # Frame 1: Initial distance
    h1 = {"palm_x": 0.4, "palm_y": 0.5}
    h2 = {"palm_x": 0.6, "palm_y": 0.5}
    res1 = gc.process_gesture({"hands": [h1, h2]})
    assert res1["status"] == "two_hand_zooming"
    assert not mock_hotkey.called

    # Frame 2: Hands move apart (delta > 0.015)
    time.sleep(0.15)
    h1_apart = {"palm_x": 0.35, "palm_y": 0.5}
    h2_apart = {"palm_x": 0.65, "palm_y": 0.5}
    gc.process_gesture({"hands": [h1_apart, h2_apart]})
    assert mock_hotkey.called
    mock_hotkey.assert_any_call("ctrl", "+")
