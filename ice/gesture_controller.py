import os
import threading
import time
import pyautogui
from loguru import logger

# Disable PyAutoGUI's built-in 0.1s pause between actions for low-latency gesture control
pyautogui.PAUSE = 0
# Failsafe: moving mouse to corner will raise FailSafeException. We clamp coords to prevent this.
pyautogui.FAILSAFE = True

_lock = threading.Lock()

# ── State ──
_last_x = None
_last_y = None
_last_pinch = False
_last_pinch_time = 0.0
_pinch_frame_count = 0
_dragging = False

# Click & Drag Disambiguation State
_pinch_active = False
_pinch_start_time = 0.0
_pinch_start_x = 0.0
_pinch_start_y = 0.0

# Tuned Gesture Thresholds
_PINCH_FRAMES_REQUIRED = 2          # Quick 2-frame debounce (~60-100ms) for snappy response
_PINCH_RATIO_THRESHOLD = 0.30       # Scale-invariant ratio engage threshold
_PINCH_RATIO_RELEASE = 0.44         # Scale-invariant ratio release threshold
_PINCH_FALLBACK_THRESHOLD = 0.065   # Engage threshold for raw distance
_PINCH_FALLBACK_RELEASE = 0.090     # Release threshold for raw distance
_PINCH_COOLDOWN = 0.25              # Seconds between allowed clicks (enables double clicks)
_CLICK_ANCHOR_MAX_DISP = 18.0       # Pixels: hand motion within this radius anchors to click
_DRAG_ENGAGE_DURATION = 0.40        # Seconds: holding pinch beyond this transitions to drag
_DEAD_ZONE = 2                      # Pixels: ignore micro sensor jitter

_ZOOM_COOLDOWN = 0.12
_last_zoom_time = 0.0
_last_scroll_y = None
_last_scroll_time = 0.0
_SCROLL_COOLDOWN = 0.06
_SCROLL_DEAD_ZONE = 0.012

# Zoom state
_last_hands_dist = None

# Orbit state
_orbiting = False
_orbit_button = "middle"
_orbit_modifier = None


def _release_active_buttons() -> None:
    """Release gesture-owned mouse buttons without disturbing user input."""
    global _dragging, _orbiting, _orbit_button, _orbit_modifier, _pinch_active
    try:
        if _dragging:
            pyautogui.mouseUp(button="left")
    except Exception:
        pass
    try:
        if _orbiting:
            pyautogui.mouseUp(button=_orbit_button)
    except Exception:
        pass
    if _orbiting and _orbit_modifier:
        try:
            pyautogui.keyUp(_orbit_modifier)
        except Exception:
            pass
    _dragging = False
    _orbiting = False
    _pinch_active = False


def _orbit_mapping(action: str) -> tuple[str, str | None]:
    """Translate a safe orbit mapping name to a mouse button/modifier."""
    mappings = {
        "middle_drag": ("middle", None),
        "right_drag": ("right", None),
        "shift_middle_drag": ("middle", "shift"),
        "ctrl_middle_drag": ("middle", "ctrl"),
        "alt_middle_drag": ("middle", "alt"),
    }
    return mappings.get(action.strip().lower(), mappings["middle_drag"])


def cancel_gesture_actions() -> None:
    """Release any mouse button held by gesture control during an interrupt."""
    with _lock:
        _release_active_buttons()

def process_gesture(payload: dict) -> dict:
    global _last_x, _last_y, _last_pinch, _last_pinch_time, _last_hands_dist
    global _pinch_frame_count, _last_zoom_time, _dragging, _last_scroll_y, _last_scroll_time, _orbiting
    global _orbit_button, _orbit_modifier, _pinch_active, _pinch_start_time, _pinch_start_x, _pinch_start_y

    hands = payload.get("hands", [])
    settings = payload.get("settings", {})
    if not hands:
        _release_active_buttons()
        _last_hands_dist = None
        _last_scroll_y = None
        _pinch_frame_count = 0
        _last_pinch = False
        _pinch_active = False
        return {"status": "no_hands"}

    sens = settings.get("sensitivity", 1.5)
    smoothing = settings.get("smoothing", 0.5)
    active_area = settings.get("activeArea", 0.6)

    # ── Zoom Logic (Two-Handed Dynamic Zoom) ──
    if len(hands) >= 2:
        h1 = hands[0]
        h2 = hands[1]
        
        _release_active_buttons()
        # Use stable palm centers if available, otherwise index fingertips
        x1 = h1.get("palm_x", h1.get("x", 0.0))
        y1 = h1.get("palm_y", h1.get("y", 0.0))
        x2 = h2.get("palm_x", h2.get("x", 0.0))
        y2 = h2.get("palm_y", h2.get("y", 0.0))
        
        # Calculate Euclidean distance between both hands
        dist = ((x1 - x2) ** 2 + (y1 - y2) ** 2) ** 0.5
        
        with _lock:
            now = time.time()
            if _last_hands_dist is not None:
                delta = dist - _last_hands_dist
                # Moving hands apart = Zoom In, Moving hands together = Zoom Out
                if delta > 0.015 and now - _last_zoom_time >= _ZOOM_COOLDOWN:
                    steps = max(1, min(4, int(abs(delta) / 0.02)))
                    for _ in range(steps):
                        pyautogui.hotkey('ctrl', '+')
                    _last_hands_dist = dist
                    _last_zoom_time = now
                elif delta < -0.015 and now - _last_zoom_time >= _ZOOM_COOLDOWN:
                    steps = max(1, min(4, int(abs(delta) / 0.02)))
                    for _ in range(steps):
                        pyautogui.hotkey('ctrl', '-')
                    _last_hands_dist = dist
                    _last_zoom_time = now
            else:
                _last_hands_dist = dist
        return {"status": "two_hand_zooming"}
    else:
        _last_hands_dist = None

    # ── Single Hand Cursor & Orbit Logic ──
    hand = hands[0]

    # Orbit mode: Fist (Grab & Rotate 3D space) or Open Palm
    # Middle-mouse viewport orbit in Blender, CAD, Google Earth, 3D viewers.
    if hand.get("gesture") == "orbit":
        if _dragging:
            _release_active_buttons()
        _last_scroll_y = None

        hx = hand.get("palm_x", hand.get("x", 0.5))
        hy = hand.get("palm_y", hand.get("y", 0.5))
        margin = (1.0 - active_area) / 2.0
        sx = 1.0 - hx
        sy = hy
        nx = max(0.0, min(1.0, (sx - margin) / active_area))
        ny = max(0.0, min(1.0, (sy - margin) / active_area))
        screen_w, screen_h = pyautogui.size()
        orbit_x = max(5, min(screen_w - 5, nx * screen_w))
        orbit_y = max(5, min(screen_h - 5, ny * screen_h))

        with _lock:
            try:
                if not _orbiting:
                    orbit_action = str(
                        settings.get("orbitAction")
                        or os.getenv("GESTURE_ORBIT_ACTION", "middle_drag")
                    )
                    _orbit_button, _orbit_modifier = _orbit_mapping(orbit_action)
                    if _orbit_modifier:
                        pyautogui.keyDown(_orbit_modifier)
                    pyautogui.mouseDown(button=_orbit_button)
                    _orbiting = True
                    _last_x = orbit_x
                    _last_y = orbit_y
                    logger.info(
                        f"[Gesture] 3D Orbit engaged with {_orbit_button}"
                        f"{('+' + _orbit_modifier) if _orbit_modifier else ''}"
                        f" (Fist/Grab) at ({orbit_x:.0f}, {orbit_y:.0f})"
                    )
                else:
                    # Smooth interpolation for orbital rotation
                    if _last_x is None:
                        _last_x, _last_y = orbit_x, orbit_y
                    alpha = max(0.15, min(0.9, 1.0 - smoothing))
                    cur_x = _last_x + alpha * (orbit_x - _last_x)
                    cur_y = _last_y + alpha * (orbit_y - _last_y)
                    pyautogui.moveTo(cur_x, cur_y)
                    _last_x, _last_y = cur_x, cur_y
            except pyautogui.FailSafeException:
                _release_active_buttons()
                logger.warning("[Gesture] Failsafe triggered; orbit released.")
            except Exception as exc:
                _release_active_buttons()
                logger.error(f"[Gesture] Orbit error: {exc}")
        return {"status": "orbiting"}

    if _orbiting:
        _release_active_buttons()

    if hand.get("gesture") == "scroll":
        if _dragging:
            try:
                pyautogui.mouseUp()
            except Exception:
                pass
            _dragging = False
        current_scroll_y = float(hand.get("scrollY", hand.get("y", 0.5)))
        if _last_scroll_y is not None:
            delta = current_scroll_y - _last_scroll_y
            now = time.time()
            if abs(delta) >= _SCROLL_DEAD_ZONE and now - _last_scroll_time >= _SCROLL_COOLDOWN:
                amount = int(max(-8, min(8, -delta * 180)))
                if amount:
                    pyautogui.scroll(amount)
                    _last_scroll_time = now
        _last_scroll_y = current_scroll_y
        _pinch_frame_count = 0
        _last_pinch = False
        return {"status": "scrolling"}
    _last_scroll_y = None

    hx = hand.get("x", 0.5)
    hy = hand.get("y", 0.5)

    # Scale-invariant pinch detection with hysteresis
    pinch_ratio = hand.get("pinchRatio")
    raw_pinch_dist = hand.get("pinchDist", 1.0)
    if pinch_ratio is not None:
        release_thresh = _PINCH_RATIO_RELEASE if _last_pinch else _PINCH_RATIO_THRESHOLD
        is_pinching = float(pinch_ratio) < release_thresh
    else:
        release_thresh = _PINCH_FALLBACK_RELEASE if _last_pinch else _PINCH_FALLBACK_THRESHOLD
        is_pinching = float(raw_pinch_dist) < release_thresh

    margin = (1.0 - active_area) / 2.0
    
    # Map camera coords to [0.0, 1.0] screen space using active area
    # MediaPipe X is inverted relative to the mirrored webcam
    sx = 1.0 - hx
    sy = hy
    
    # Clamp and normalize
    nx = max(0.0, min(1.0, (sx - margin) / active_area))
    ny = max(0.0, min(1.0, (sy - margin) / active_area))

    screen_w, screen_h = pyautogui.size()
    
    target_x = nx * screen_w
    target_y = ny * screen_h
    
    target_x = max(5, min(screen_w - 5, target_x))
    target_y = max(5, min(screen_h - 5, target_y))

    with _lock:
        if _last_x is None:
            _last_x = target_x
            _last_y = target_y
        
        # Adaptive velocity-based smoothing (1€-filter concept):
        # Fast hand motion -> higher alpha (near-zero lag)
        # Slow / fine targeting -> lower alpha (eliminates human hand tremor)
        speed = ((target_x - _last_x) ** 2 + (target_y - _last_y) ** 2) ** 0.5
        alpha = 0.16 + 0.68 * (speed / (speed + 22.0))
        alpha = max(0.12, min(0.88, alpha))
        
        current_x = _last_x + alpha * (target_x - _last_x)
        current_y = _last_y + alpha * (target_y - _last_y)
        
        # Dead zone: only update last position if moved beyond micro-jitter threshold
        dx = abs(current_x - _last_x)
        dy = abs(current_y - _last_y)
        if dx > _DEAD_ZONE or dy > _DEAD_ZONE:
            _last_x = current_x
            _last_y = current_y
        else:
            current_x = _last_x
            current_y = _last_y

        try:
            now = time.time()
            if is_pinching:
                _pinch_frame_count += 1
            else:
                _pinch_frame_count = 0

            # ── Pinch Engagement & Click Anchor ──
            pinch_confirmed = _pinch_frame_count >= _PINCH_FRAMES_REQUIRED
            if pinch_confirmed and not _pinch_active:
                if now - _last_pinch_time >= _PINCH_COOLDOWN:
                    _pinch_active = True
                    _pinch_start_time = now
                    _pinch_start_x = current_x
                    _pinch_start_y = current_y
                    _dragging = False

            # While pinch is active: distinguish click vs intentional drag
            if _pinch_active:
                disp = ((current_x - _pinch_start_x) ** 2 + (current_y - _pinch_start_y) ** 2) ** 0.5
                
                if not _dragging:
                    # If held beyond drag duration or moved past drag radius -> transition to drag
                    if disp >= _CLICK_ANCHOR_MAX_DISP or (now - _pinch_start_time >= _DRAG_ENGAGE_DURATION):
                        pyautogui.mouseDown(_pinch_start_x, _pinch_start_y)
                        _dragging = True
                        logger.info(f"[Gesture] Drag engaged at ({_pinch_start_x:.0f}, {_pinch_start_y:.0f})")
                    else:
                        # Anchor cursor firmly in place: prevents slipping off buttons during pinch
                        current_x = _pinch_start_x
                        current_y = _pinch_start_y

            # Move pointer to active position
            pyautogui.moveTo(current_x, current_y)

            # ── Pinch Release (Click vs Drop) ──
            if _pinch_active and not is_pinching:
                if _dragging:
                    pyautogui.mouseUp()
                    _dragging = False
                    logger.info(f"[Gesture] Drag released at ({current_x:.0f}, {current_y:.0f})")
                else:
                    # Clean, instantaneous click at the original anchor coordinates
                    pyautogui.click(_pinch_start_x, _pinch_start_y)
                    logger.info(f"[Gesture] Precise click triggered at ({_pinch_start_x:.0f}, {_pinch_start_y:.0f})")

                _pinch_active = False
                _pinch_frame_count = 0
                _last_pinch_time = now

            _last_pinch = is_pinching
        except pyautogui.FailSafeException:
            logger.warning("[Gesture] Failsafe triggered. Resetting to center.")
            _last_x = screen_w / 2
            _last_y = screen_h / 2
            _release_active_buttons()
        except Exception as e:
            logger.error(f"[Gesture] Error moving mouse: {e}")

    return {"status": "ok"}
