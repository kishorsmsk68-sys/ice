"""
ice/floating_ui.py
──────────────────
Jarvis-style Floating UI for Ice AI

UX Flow:
  1. HIDDEN by default — invisible, zero footprint
  2. WAKE WORD  → minimal pill slides up from bottom, mic auto-activates
  3. LISTENING  → pill glows, waveform animates; transcript appears above pill
  4. COMMAND    → pill shrinks to tiny status dot, AI runs in background
  5. APPROVAL   → pill expands with approval card (slide-up), hides after decision
  6. DONE       → pill expands with result card (slide-up), then auto-hides after 10m
  7. MANUAL MIC → small mic button on right of pill triggers voice at any time

Design: Minimal, rounded pill (Google Spotlight / Siri Bar style)
  • Translucent dark glass  with soft glow border
  • Response cards slide up from above the pill with spring easing
  • Everything else is invisible — no clutter on screen
"""

from __future__ import annotations

import json
import math
from pathlib import Path
import queue
import threading
import time
from typing import Any, Callable, Optional

from loguru import logger

try:
    from PySide6.QtCore import (
        Qt, QTimer, QPoint, QRect, QRectF, Signal, QObject, QEvent,
        QPropertyAnimation, QEasingCurve, QPointF, QSize,
        QSequentialAnimationGroup, QPauseAnimation
    )
    from PySide6.QtGui import (
        QPainter, QColor, QPen, QBrush, QLinearGradient,
        QRadialGradient, QConicalGradient, QFont, QMouseEvent, QKeyEvent,
        QRegion
    )
    from PySide6.QtWidgets import (
        QApplication, QWidget, QVBoxLayout, QHBoxLayout, QLabel, QLineEdit,
        QPushButton, QGraphicsDropShadowEffect, QFrame, QSizePolicy,
        QScrollArea, QGraphicsOpacityEffect, QSpacerItem, QProgressBar
    )
    _PYSIDE_OK = True
except ImportError:
    _PYSIDE_OK = False
    logger.error("[FloatingUI] PySide6 not found. UI disabled. Run: pip install PySide6")
    class FloatingUI:
        def __init__(self, *a, **kw): pass
        def start(self): pass
        def stop(self): pass
        def show(self): pass
        def show_for_voice(self): pass
        def dismiss(self): pass
        def hide_for_task(self, *a, **kw): return True
        def restore_after_task(self): pass
        def request_approval(self, *a, **kw):
            logger.warning("[FloatingUI] Headless fallback: denying approval request by default (fail-safe).")
            return False
        def emit(self, *a, **kw): pass
        def set_amplitude(self, *a, **kw): pass
        def set_live_transcript(self, *a, **kw): pass
        def keep_open(self, *a, **kw): pass
        def set_step_progress(self, *a, **kw): pass
        def type_transcript(self, *a, **kw): pass
        def type_and_submit(self, *a, **kw): pass


if _PYSIDE_OK:
    # ── Studio Obsidian Palette (Human-Crafted Minimalist Aesthetic) ─────────

    _NAVY        = "#0b0d13"   # Matte Obsidian base
    _NAVY_LIGHT  = "#12161f"   # Slate glass surface
    _NAVY_LIFT   = "#181e2b"   # Elevated card surface
    _ACCENT      = "#0ea5e9"   # Crisp Electric Cyan
    _ACCENT2     = "#38bdf8"   # Sky Blue highlight
    _ACCENT3     = "#0284c7"   # Deep Cyan
    _BLUE        = "#3b82f6"   # Vibrant Blue
    _GREEN       = "#10b981"   # Verified Emerald
    _YELLOW      = "#f59e0b"   # Amber Confirmation
    _RED         = "#f43f5e"   # Rose Destructive
    _TEXT        = "#f8fafc"   # High-contrast Crisp White
    _TEXT2       = "#94a3b8"   # Slate Grey secondary
    _TEXT3       = "#64748b"   # Muted metadata
    _MUTED       = "#334155"   # Inactive elements
    _BORDER_BASE = "#1e293b"   # Hairline glass frame
    _WHITE       = "#ffffff"
    _FONT        = "'Segoe UI Variable', 'Segoe UI', -apple-system, BlinkMacSystemFont, Arial, sans-serif"
    _MONO_FONT   = "'JetBrains Mono', 'Consolas', 'Cascadia Code', monospace"

    def rgba(hex_color: str, alpha: float) -> str:
        h = hex_color.lstrip("#")
        r, g, b = int(h[0:2], 16), int(h[2:4], 16), int(h[4:6], 16)
        a = int(alpha * 255)
        return f"rgba({r}, {g}, {b}, {a})"

    def lerp_color(c1: QColor, c2: QColor, t: float) -> QColor:
        t = max(0.0, min(1.0, t))
        return QColor(
            int(c1.red()   + (c2.red()   - c1.red())   * t),
            int(c1.green() + (c2.green() - c1.green()) * t),
            int(c1.blue()  + (c2.blue()  - c1.blue())  * t),
        )

    # ── Waveform ──────────────────────────────────────────────────────────────────

    class WaveformWidget(QWidget):
        def __init__(self, parent=None):
            super().__init__(parent)
            self.setFixedHeight(22)
            self.setMinimumWidth(60)
            self.amplitude  = 0.0
            self._smooth    = 0.0
            self._phase     = 0.0
            self.is_listening = False
            self._bars      = 18
            self._timer     = QTimer(self)
            self._timer.timeout.connect(self._tick)
            self._timer.start(28)

        def _tick(self):
            self._smooth += (self.amplitude - self._smooth) * 0.22
            self._phase  = (self._phase + 0.13) % (2 * math.pi)
            self.update()

        def paintEvent(self, ev):
            p = QPainter(self)
            p.setRenderHint(QPainter.RenderHint.Antialiasing)
            w, h = self.width(), self.height()
            n, bw, gap = self._bars, 2.5, 3.0
            total = n * (bw + gap) - gap
            sx = (w - total) / 2
            cy = h / 2
            for i in range(n):
                dist   = abs(i - n / 2) / (n / 2)
                factor = math.cos(dist * math.pi / 2)
                phase  = math.sin(self._phase + i * 0.45) * 0.5 + 0.5
                if self.is_listening and self._smooth > 0.01:
                    hv = 2 + factor * self._smooth * (h - 4) * (0.4 + 0.6 * phase)
                    c  = lerp_color(QColor(_ACCENT), QColor(_ACCENT2), i / max(n - 1, 1))
                    c.setAlpha(int(170 + 85 * factor * self._smooth))
                else:
                    hv = 1.8 + factor * 1.2
                    c  = QColor(_MUTED)
                    c.setAlpha(60)
                x = sx + i * (bw + gap)
                p.setPen(Qt.PenStyle.NoPen)
                p.setBrush(c)
                p.drawRoundedRect(QRectF(x, cy - hv / 2, bw, hv), bw / 2, bw / 2)

    # ── Signal Relay (cross-thread safe) ─────────────────────────────────────────

    class SignalRelay(QObject):
        wake_triggered   = Signal()          # wake word detected → show pill
        task_started     = Signal()          # keep pill alive while task runs
        hide_for_task_requested = Signal(object) # object is a threading.Event
        approval_needed  = Signal(dict)      # show approval card
        task_done        = Signal(str)       # show result and stay visible
        mic_activated    = Signal()          # highlight mic
        listening_update = Signal(bool)      # listening on/off
        amplitude_update = Signal(float)
        transcript_update= Signal(str)
        type_requested   = Signal(str)
        interaction_started = Signal()      # typing, mic use, or speech began
        step_progress    = Signal(float)     # visual step progress indicator

    # ── Message card: slide-up + fade ────────────────────────────────────────────

    class ResponseCard(QFrame):
        """Single response / approval card — slides up from invisible."""

        def __init__(self, text: str, card_type: str = "response", parent=None):
            super().__init__(parent)
            self.setObjectName("responseCard")
            self._raw_text = str(text).strip()
            self.card_type = card_type
            self.setMinimumWidth(0)
            # The host window has a fixed 580px width. A long URL or an
            # unbroken token must never make Qt request a wider top-level
            # window (which produces QWindowsWindow geometry warnings).
            self.setMaximumWidth(540)
            self.setSizePolicy(QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Maximum)

            if card_type == "approval":
                border_c = rgba(_YELLOW, 0.50)
                bg_c     = rgba(_NAVY_LIFT, 0.92)
            elif card_type == "user":
                border_c = rgba(_ACCENT, 0.12)
                bg_c     = rgba(_NAVY_LIFT, 0.80)
            else:
                border_c = rgba(_ACCENT, 0.18)
                bg_c     = rgba(_NAVY, 0.90)

            self.setStyleSheet(
                f"QFrame#responseCard {{ background: {bg_c}; "
                f"border: 1px solid {border_c}; border-radius: 20px; }}"
            )

            layout = QVBoxLayout(self)
            layout.setContentsMargins(18, 14, 18, 12)
            layout.setSpacing(6)

            # Top row: message content on left, small copy button on right
            top_row = QHBoxLayout()
            top_row.setContentsMargins(0, 0, 0, 0)
            top_row.setSpacing(8)

            lbl = QLabel(self._raw_text)
            lbl.setWordWrap(True)
            # Keep long response text from advertising its unwrapped width as
            # a hard minimum and forcing Qt to resize the frameless window.
            lbl.setMinimumWidth(0)
            lbl.setMaximumWidth(460)
            lbl.setSizePolicy(QSizePolicy.Policy.Ignored, QSizePolicy.Policy.Preferred)
            lbl.setTextInteractionFlags(Qt.TextInteractionFlag.TextSelectableByMouse)
            lbl.setStyleSheet(
                f"color: {_TEXT}; font-family: {_FONT}; font-size: 14px; "
                "background: transparent; border: none;"
            )
            top_row.addWidget(lbl, stretch=1)

            # Small clipboard copy button
            self.copy_btn = QPushButton("📋", self)
            self.copy_btn.setObjectName("copyButton")
            self.copy_btn.setFixedSize(26, 26)
            self.copy_btn.setCursor(Qt.CursorShape.PointingHandCursor)
            self.copy_btn.setToolTip("Copy to clipboard")
            self.copy_btn.setStyleSheet(
                f"QPushButton {{ color: {_TEXT2}; background: {rgba(_MUTED, 0.25)}; "
                f"border: 1px solid {rgba(_BORDER_BASE, 0.4)}; border-radius: 6px; font-size: 11px; }} "
                f"QPushButton:hover {{ color: {_TEXT}; background: {rgba(_ACCENT, 0.25)}; "
                f"border: 1px solid {rgba(_ACCENT, 0.5)}; }}"
            )
            self.copy_btn.clicked.connect(self._copy_to_clipboard)
            top_row.addWidget(self.copy_btn, 0, Qt.AlignmentFlag.AlignTop | Qt.AlignmentFlag.AlignRight)

            layout.addLayout(top_row)

            # Opacity effect for fade
            self._oe = QGraphicsOpacityEffect(self)
            self._oe.setOpacity(0.0)
            self.setGraphicsEffect(self._oe)
            self.setMaximumHeight(0)

        def _copy_to_clipboard(self):
            app = QApplication.instance()
            if app:
                clipboard = app.clipboard()
                if clipboard:
                    clipboard.setText(self._raw_text)
            self.copy_btn.setText("✓")
            QTimer.singleShot(1500, lambda: self.copy_btn.setText("📋") if hasattr(self, "copy_btn") and self.copy_btn else None)

        def copy_text(self) -> str:
            """Copy card text to clipboard and return it."""
            self._copy_to_clipboard()
            return self._raw_text

        def animate_in(self):
            self.setMaximumHeight(16_777_215)
            target_h = max(self.sizeHint().height(), 60)
            self.setMaximumHeight(0)

            self._anim_h = QPropertyAnimation(self, b"maximumHeight", self)
            self._anim_h.setDuration(320)
            self._anim_h.setStartValue(0)
            self._anim_h.setEndValue(target_h)
            self._anim_h.setEasingCurve(QEasingCurve.Type.OutCubic)
            self._anim_h.finished.connect(lambda: self.setMaximumHeight(16_777_215))

            self._anim_o = QPropertyAnimation(self._oe, b"opacity", self)
            self._anim_o.setDuration(260)
            self._anim_o.setStartValue(0.0)
            self._anim_o.setEndValue(1.0)
            self._anim_o.setEasingCurve(QEasingCurve.Type.OutCubic)

            self._anim_h.start()
            self._anim_o.start()

        def animate_out(self, on_done: Callable | None = None):
            self._anim_h2 = QPropertyAnimation(self, b"maximumHeight", self)
            self._anim_h2.setDuration(240)
            self._anim_h2.setStartValue(self.height())
            self._anim_h2.setEndValue(0)
            self._anim_h2.setEasingCurve(QEasingCurve.Type.InCubic)

            self._anim_o2 = QPropertyAnimation(self._oe, b"opacity", self)
            self._anim_o2.setDuration(200)
            self._anim_o2.setStartValue(1.0)
            self._anim_o2.setEndValue(0.0)
            self._anim_o2.setEasingCurve(QEasingCurve.Type.InCubic)

            if on_done:
                self._anim_h2.finished.connect(on_done)
            self._anim_h2.start()
            self._anim_o2.start()

    # ── Step progress indicator (between cards and pill) ─────────────────────────

    class StepProgressBar(QWidget):
        """Clean visual progress bar between cards and pill."""

        def __init__(self, parent=None):
            super().__init__(parent)
            self.setFixedHeight(4)
            self.setMaximumWidth(540)
            self.setMinimumWidth(0)
            self.setSizePolicy(QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Fixed)
            self._progress: float = 0.0
            self.setVisible(False)

        def set_progress(self, frac: float):
            self._progress = max(0.0, min(1.0, float(frac)))
            if self._progress > 0.0:
                if not self.isVisible():
                    self.setVisible(True)
            else:
                if self.isVisible():
                    self.setVisible(False)
            self.update()

        def progress(self) -> float:
            return self._progress

        def paintEvent(self, ev):
            if not self.isVisible() or self._progress <= 0.0:
                return
            p = QPainter(self)
            p.setRenderHint(QPainter.RenderHint.Antialiasing)
            w, h = self.width(), self.height()
            r = h / 2

            # Subtle background track
            p.setPen(Qt.PenStyle.NoPen)
            p.setBrush(QColor(255, 255, 255, 24))
            p.drawRoundedRect(QRectF(0, 0, w, h), r, r)

            # Gradient progress fill
            fill_w = max(h, w * self._progress)
            grad = QLinearGradient(0, 0, fill_w, 0)
            grad.setColorAt(0.0, QColor(_ACCENT))
            grad.setColorAt(1.0, QColor(_ACCENT2))
            p.setBrush(grad)
            p.drawRoundedRect(QRectF(0, 0, fill_w, h), r, r)

    # ── Pill widget (search bar) ──────────────────────────────────────────────────

    class PillWidget(QFrame):
        """The compact bottom pill — the only thing visible most of the time."""

        submitted = Signal(str)
        mic_clicked = Signal()
        interaction_started = Signal()

        def __init__(self, parent=None):
            super().__init__(parent)
            self.setObjectName("pill")
            self.setFixedHeight(52)
            self.setMinimumWidth(360)
            # 580px window - 40px outer margins = 540px usable width.
            self.setMaximumWidth(540)
            self.setSizePolicy(QSizePolicy.Policy.Preferred, QSizePolicy.Policy.Fixed)

            self._is_listening = False
            self._glow_phase   = 0.0
            self._glow_timer   = QTimer(self)
            self._glow_timer.timeout.connect(self._tick_glow)
            self._glow_timer.start(30)

            self._setup_style()
            self._build_layout()

        def _setup_style(self):
            self.setStyleSheet(
                "QFrame#pill {"
                f"  background: {rgba(_NAVY_LIGHT, 0.92)};"
                "  border-radius: 26px;"
                "}"
            )
            shadow = QGraphicsDropShadowEffect(self)
            shadow.setBlurRadius(36)
            shadow.setColor(QColor(0, 0, 0, 180))
            shadow.setOffset(0, 6)
            self.setGraphicsEffect(shadow)

        def _build_layout(self):
            row = QHBoxLayout(self)
            row.setContentsMargins(18, 0, 8, 0)
            row.setSpacing(10)

            # Input field
            self.input_field = QLineEdit(self)
            self.input_field.setPlaceholderText("Say something or type a command…")
            self.input_field.setStyleSheet(
                f"QLineEdit {{ background: transparent; border: none; "
                f"color: {_TEXT}; font-family: {_FONT}; font-size: 15px; }}"
                f"QLineEdit::placeholder {{ color: {_TEXT3}; }}"
            )
            self.input_field.returnPressed.connect(self._on_enter)
            row.addWidget(self.input_field, stretch=1)

            # Kept for audio animation state; the pill itself stays three-part:
            # text field, mic button, send button.
            self.wave = WaveformWidget(self)
            self.wave.setFixedWidth(60)
            self.wave.setVisible(False)

            # Mic button
            self.mic_btn = QPushButton("\ue720", self)
            self.mic_btn.setFixedSize(40, 40)
            self.mic_btn.setCursor(Qt.CursorShape.PointingHandCursor)
            mic_font = QFont("Segoe MDL2 Assets")
            mic_font.setPixelSize(18)
            self.mic_btn.setFont(mic_font)
            self.mic_btn.setToolTip("Microphone")
            self._set_mic_style(False)
            self.mic_btn.clicked.connect(self.mic_clicked.emit)
            row.addWidget(self.mic_btn)

            self.send_btn = QPushButton("↑", self)
            self.send_btn.setFixedSize(40, 40)
            self.send_btn.setCursor(Qt.CursorShape.PointingHandCursor)
            self.send_btn.setToolTip("Send")
            self.send_btn.setStyleSheet(
                f"QPushButton {{ color: {_TEXT}; background: #294787; border: 0; "
                "border-radius: 20px; font-size: 18px; font-weight: 700; } "
                "QPushButton:hover { background: #3961aa; }"
                f"QPushButton:disabled {{ color: {rgba(_TEXT2, 0.45)}; "
                f"background: {rgba(_MUTED, 0.26)}; }}"
            )
            self.send_btn.clicked.connect(self._on_send)
            self.send_btn.setEnabled(False)
            row.addWidget(self.send_btn)
            self.input_field.textChanged.connect(self._on_text_changed)
            self.input_field.installEventFilter(self)

        def eventFilter(self, obj, event):
            if obj is self.input_field and event.type() in (
                QEvent.Type.MouseButtonPress,
                QEvent.Type.KeyPress,
            ):
                self.interaction_started.emit()
            return super().eventFilter(obj, event)

        def _on_text_changed(self, text: str):
            has_text = bool(text.strip())
            self.send_btn.setEnabled(has_text)
            if has_text:
                self.interaction_started.emit()

        def _on_send(self):
            text = self.input_field.text().strip()
            if text:
                self.submitted.emit(text)
                self.input_field.clear()

        def _set_mic_style(self, active: bool):
            if active:
                style = (
                    f"QPushButton {{ color: {_WHITE}; background: {rgba(_ACCENT, 0.34)}; "
                    f"border: 1.5px solid {rgba(_ACCENT, 0.82)}; border-radius: 20px; }}"
                    f"QPushButton:hover {{ background: {rgba(_ACCENT, 0.48)}; }}"
                )
                glow = QGraphicsDropShadowEffect(self.mic_btn)
                glow.setBlurRadius(30)
                glow.setColor(QColor(91, 200, 255, 210))
                glow.setOffset(0, 0)
                self.mic_btn.setGraphicsEffect(glow)
            else:
                style = (
                    f"QPushButton {{ color: {_TEXT}; background: {rgba(_MUTED, 0.30)}; "
                    "border: none; border-radius: 20px; }"
                    f"QPushButton:hover {{ background: {rgba(_ACCENT, 0.15)}; }}"
                )
                self.mic_btn.setGraphicsEffect(None)
            self.mic_btn.setStyleSheet(style)

        def set_listening(self, active: bool):
            self._is_listening = active
            self.wave.is_listening = active
            self.wave.setVisible(False)
            self._set_mic_style(active)
            if active:
                self.input_field.setPlaceholderText("Listening…")
            else:
                self.input_field.setPlaceholderText("Say something or type a command…")
            self.update()

        def set_amplitude(self, amp: float):
            self.wave.amplitude = amp

        def set_transcript(self, text: str):
            if text:
                self.input_field.setPlaceholderText(text[-60:] if len(text) > 60 else text)

        def _on_enter(self):
            self._on_send()

        def mousePressEvent(self, ev: QMouseEvent):
            if ev.button() == Qt.MouseButton.LeftButton:
                win = self.window()
                if win and hasattr(win, "mousePressEvent") and win is not self:
                    win.mousePressEvent(ev)
            super().mousePressEvent(ev)

        def mouseMoveEvent(self, ev: QMouseEvent):
            win = self.window()
            if win and hasattr(win, "mouseMoveEvent") and win is not self:
                win.mouseMoveEvent(ev)
            super().mouseMoveEvent(ev)

        def mouseReleaseEvent(self, ev: QMouseEvent):
            win = self.window()
            if win and hasattr(win, "mouseReleaseEvent") and win is not self:
                win.mouseReleaseEvent(ev)
            super().mouseReleaseEvent(ev)

        def _tick_glow(self):
            if self._is_listening:
                self._glow_phase = (self._glow_phase + 0.07) % (2 * math.pi)
                self.update()

        def paintEvent(self, event):
            super().paintEvent(event)
            if not self._is_listening:
                return
            p = QPainter(self)
            p.setRenderHint(QPainter.RenderHint.Antialiasing)
            p.setClipping(False)
            pulse = (math.sin(self._glow_phase) + 1) / 2
            pen_color = QColor(_ACCENT)
            pen_color.setAlpha(int(80 + 120 * pulse))
            pen = QPen(pen_color, 1.8)
            p.setPen(pen)
            p.setBrush(Qt.BrushStyle.NoBrush)
            r = self.rect().adjusted(1, 1, -1, -1)
            p.drawRoundedRect(r, 25, 25)

    # ── Small animated orb dot ────────────────────────────────────────────────────

    class OrbDot(QWidget):
        def __init__(self, parent=None):
            super().__init__(parent)
            self.setFixedSize(28, 28)
            self._phase   = 0.0
            self._active  = False
            self._c1      = QColor(_ACCENT)
            self._c2      = QColor(_ACCENT2)
            self._angle   = 0.0
            self._timer   = QTimer(self)
            self._timer.timeout.connect(self._tick)
            self._timer.start(30)

        def _tick(self):
            self._phase  = (self._phase + 0.04) % (2 * math.pi)
            self._angle  = (self._angle - (4.0 if self._active else 1.5)) % 360
            self.update()

        def set_listening(self, v: bool):
            self._active = v

        def paintEvent(self, ev):
            p = QPainter(self)
            p.setRenderHint(QPainter.RenderHint.Antialiasing)
            cx, cy = self.width() / 2, self.height() / 2
            r       = 11
            pulse   = (math.sin(self._phase) + 1) / 2

            # Glow
            glow_c = QColor(self._c1)
            glow_c.setAlpha(int(30 + 50 * pulse) if self._active else 20)
            glow = QRadialGradient(QPointF(cx, cy), r * 1.5)
            glow.setColorAt(0.2, glow_c)
            glow_end = QColor(self._c1); glow_end.setAlpha(0)
            glow.setColorAt(1.0, glow_end)
            p.setPen(Qt.PenStyle.NoPen)
            p.setBrush(glow)
            p.drawEllipse(QPointF(cx, cy), r * 1.5, r * 1.5)

            # Ring
            grad = QConicalGradient(QPointF(cx, cy), self._angle)
            grad.setColorAt(0.0, self._c1)
            grad.setColorAt(0.5, self._c2)
            grad.setColorAt(1.0, self._c1)
            p.setPen(QPen(grad, 2.0 if self._active else 1.2))
            p.setBrush(Qt.BrushStyle.NoBrush)
            p.drawEllipse(QPointF(cx, cy), r - 1, r - 1)

            # Core dot
            dot_r = 3.5 + 1.5 * pulse if self._active else 2.5
            dot_c = QColor(self._c1)
            dot_c.setAlpha(int(180 + 75 * pulse))
            p.setBrush(dot_c)
            p.setPen(Qt.PenStyle.NoPen)
            p.drawEllipse(QPointF(cx, cy), dot_r, dot_r)

    # ── Main window ───────────────────────────────────────────────────────────────

    class MainWindow(QWidget):
        """
        Layout (bottom of screen, centred):

            ┌──────────── cards area (hidden initially) ─────────────┐
            │  [ResponseCard slide-up here]                          │
            └────────────────────────────────────────────────────────┘
            ┌──────────── pill (always visible when shown) ──────────┐
            │  ○ [input field ......................] ~~~ 🎤          │
            └────────────────────────────────────────────────────────┘
        """

        def __init__(self, command_queue: queue.Queue, status_provider: Callable,
                     voice_callback: Callable, relay: "SignalRelay"):
            super().__init__()
            self.command_queue  = command_queue
            self.status_provider = status_provider
            self.voice_callback  = voice_callback
            self._relay          = relay
            self._cards: list[ResponseCard] = []
            self._last_speech    = ""
            self._auto_hide_timer = None
            self._idle_hide_timer = None

            self.setWindowFlags(
                Qt.WindowType.FramelessWindowHint
                | Qt.WindowType.WindowStaysOnTopHint
                | Qt.WindowType.Tool
            )
            self.setAttribute(Qt.WidgetAttribute.WA_TranslucentBackground)
            self.setAttribute(Qt.WidgetAttribute.WA_ShowWithoutActivating)

            # Drag support & persistent position
            self._drag_pos: QPoint | None = None
            self._custom_pos: QPoint | None = None

            self._build_ui()
            self.setFixedWidth(580)
            self._load_position()
            self._connect_relay()

            # Poll status from agent thread
            self._poll_timer = QTimer(self)
            self._poll_timer.timeout.connect(self._poll_updates)
            self._poll_timer.start(60)

        def _build_ui(self):
            outer = QVBoxLayout(self)
            outer.setContentsMargins(20, 20, 20, 20)
            outer.setSpacing(8)

            # ── Cards area (responses slide up here) ──────────────────────────
            self._cards_host = QWidget(self)
            self._cards_host.setMinimumWidth(0)
            self._cards_host.setMaximumWidth(540)
            self._cards_host.setSizePolicy(QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Preferred)
            self._cards_host.setStyleSheet("background: transparent;")
            self._cards_layout = QVBoxLayout(self._cards_host)
            self._cards_layout.setContentsMargins(0, 0, 0, 0)
            self._cards_layout.setSpacing(6)
            self._cards_host.setVisible(False)
            outer.addWidget(self._cards_host)

            # ── Visual Progress Indicator (between cards and pill) ────────────
            self._step_progress_bar = StepProgressBar(self)
            self.step_progress_bar = self._step_progress_bar
            outer.addWidget(self._step_progress_bar)

            # ── Pill ──────────────────────────────────────────────────────────
            self._pill = PillWidget(self)
            self._pill.submitted.connect(self._on_submitted)
            self._pill.mic_clicked.connect(self._on_mic_clicked)

            pill_row = QHBoxLayout()
            pill_row.addStretch(1)
            pill_row.addWidget(self._pill)
            pill_row.addStretch(1)
            outer.addLayout(pill_row)

        def _connect_relay(self):
            r = self._relay
            r.wake_triggered.connect(self._on_wake)
            r.task_started.connect(self._on_task_started)
            if hasattr(r, 'hide_for_task_requested'):
                r.hide_for_task_requested.connect(self._on_hide_for_task_requested)
            r.approval_needed.connect(self._on_approval_needed)
            r.task_done.connect(self._on_task_done)
            r.listening_update.connect(self._pill.set_listening)
            r.amplitude_update.connect(self._pill.set_amplitude)
            r.transcript_update.connect(self._pill.set_transcript)
            r.type_requested.connect(self._on_type_requested)
            r.mic_activated.connect(lambda: self._pill.set_listening(True))
            r.interaction_started.connect(self._cancel_idle_hide)
            self._pill.interaction_started.connect(self._cancel_idle_hide)
            if hasattr(r, 'step_progress'):
                r.step_progress.connect(self.set_step_progress)

        def set_step_progress(self, frac: float):
            """Update clean visual progress indicator between cards and pill."""
            if hasattr(self, '_step_progress_bar'):
                self._step_progress_bar.set_progress(frac)

        # ── Relay handlers ────────────────────────────────────────────────────

        def _on_wake(self):
            """Wake word detected: slide the pill up from bottom."""
            self._clear_cards()
            self._cards_host.setVisible(False)
            self.set_step_progress(0.0)
            self._slide_in()
            self._pill.set_listening(True)
            # Keep the wake surface available for the user, but retire it
            # after 10 minutes of complete inactivity.
            self._schedule_idle_hide(10 * 60 * 1000)

        def _on_task_started(self):
            """Task in progress: immediately hide so it doesn't obstruct."""
            self._cancel_auto_hide()
            self._cancel_idle_hide()
            self.set_step_progress(0.0)
            self._pill.set_listening(False)
            self._pill.set_amplitude(0.0)
            self._slide_out()

        def _on_hide_for_task_requested(self, done_event: Optional[Any] = None) -> None:
            """Immediately and synchronously hide the window without animation to prevent visual contamination."""
            self._cancel_auto_hide()
            self._cancel_idle_hide()
            self.set_step_progress(0.0)
            self._pill.set_listening(False)
            self._pill.set_amplitude(0.0)
            if hasattr(self, "_anim_pos_out") and self._anim_pos_out and self._anim_pos_out.state() == QPropertyAnimation.State.Running:
                self._anim_pos_out.stop()
            if hasattr(self, "_anim_op_out") and self._anim_op_out and self._anim_op_out.state() == QPropertyAnimation.State.Running:
                self._anim_op_out.stop()
            self.setWindowOpacity(0.0)
            self.hide()
            if done_event is not None and hasattr(done_event, "set"):
                done_event.set()

        def _on_notification(self, payload: dict):
            """Show notification card, wait for Open/Ignore decision."""
            self._cancel_auto_hide()
            self._slide_in()
            self.show()
            self.showNormal()
            self.raise_()
            self.activateWindow()
            card = ResponseCard(
                f"🔔  {payload.get('action','New Notification')}\n\n{payload.get('reason','')}",
                card_type="approval"
            )
            # Buttons
            btn_row = QHBoxLayout()
            ignore = QPushButton("Ignore")
            open_btn = QPushButton("Open")
            for b in (ignore, open_btn):
                b.setFixedHeight(32)
                b.setCursor(Qt.CursorShape.PointingHandCursor)
            ignore.setStyleSheet(
                f"QPushButton {{ color: {_TEXT2}; background: transparent; "
                f"border: 1px solid {rgba(_TEXT2, 0.35)}; border-radius: 16px; padding: 0 16px; }}"
            )
            open_btn.setStyleSheet(
                f"QPushButton {{ color: #07111f; background: {_BLUE}; "
                "border: 0; border-radius: 16px; padding: 0 18px; font-weight: 700; }"
            )
            def decide(v: bool):
                payload["decision"]["value"] = v
                payload["done"].set()
                card.animate_out(on_done=lambda: (
                    self._cards.remove(card) if card in self._cards else None,
                    card.deleteLater(),
                    self._slide_out() if not self._cards else None
                ))
            ignore.clicked.connect(lambda: decide(False))
            open_btn.clicked.connect(lambda: decide(True))
            card.layout().addLayout(btn_row)
            btn_row.addStretch(1)
            btn_row.addWidget(ignore)
            btn_row.addWidget(open_btn)
            self._add_card(card)

        def _on_approval_needed(self, payload: dict):
            """Show approval card with visual timeout awareness, then wait for user decision."""
            self._cancel_auto_hide()
            self._slide_in()
            self.show()
            self.showNormal()
            self.raise_()
            self.activateWindow()
            card = ResponseCard(
                f"⚠  Permission needed\n\n{payload.get('action','Action')}\n{payload.get('reason','')}",
                card_type="approval"
            )

            # Timeout configuration (seconds)
            timeout_s = float(payload.get("timeout") or payload.get("timeout_s") or 60.0)

            # Timeout progress bar
            timeout_bar = QProgressBar(card)
            timeout_bar.setFixedHeight(3)
            timeout_bar.setTextVisible(False)
            timeout_bar.setRange(0, 1000)
            timeout_bar.setValue(1000)
            timeout_bar.setStyleSheet(f"""
                QProgressBar {{
                    background: {rgba(_MUTED, 0.4)};
                    border: none;
                    border-radius: 1.5px;
                }}
                QProgressBar::chunk {{
                    background: {_YELLOW};
                    border-radius: 1.5px;
                }}
            """)
            card.layout().addWidget(timeout_bar)
            card.timeout_bar = timeout_bar

            # Buttons & timeout label row
            btn_row = QHBoxLayout()
            timeout_lbl = QLabel(f"Auto-deny in {int(timeout_s)}s", card)
            timeout_lbl.setStyleSheet(f"color: {_TEXT3}; font-size: 11px; font-family: {_FONT};")
            card.timeout_lbl = timeout_lbl

            deny  = QPushButton("Decline")
            allow = QPushButton("Allow")
            for b in (deny, allow):
                b.setFixedHeight(32)
                b.setCursor(Qt.CursorShape.PointingHandCursor)
            deny.setStyleSheet(
                f"QPushButton {{ color: {_TEXT2}; background: transparent; "
                f"border: 1px solid {rgba(_TEXT2, 0.35)}; border-radius: 16px; padding: 0 16px; }}"
            )
            allow.setStyleSheet(
                f"QPushButton {{ color: #07111f; background: {_YELLOW}; "
                "border: 0; border-radius: 16px; padding: 0 18px; font-weight: 700; }"
            )

            timer = QTimer(card)
            card.timeout_timer = timer
            remaining_ms = int(timeout_s * 1000)
            total_ms = remaining_ms

            card_closed = False

            def _close_card():
                nonlocal card_closed
                if card_closed:
                    return
                card_closed = True
                if timer.isActive():
                    timer.stop()
                card.animate_out(on_done=lambda: (
                    self._cards.remove(card) if card in self._cards else None,
                    card.deleteLater(),
                    self._slide_out()  # immediately hide after decision
                ))

            def decide(v: bool):
                lock = payload.get("lock")
                if lock is not None:
                    with lock:
                        if not payload["done"].is_set():
                            payload["decision"]["value"] = v
                            payload["done"].set()
                elif not payload["done"].is_set():
                    payload["decision"]["value"] = v
                    payload["done"].set()
                _close_card()

            def _on_tick():
                nonlocal remaining_ms
                if payload["done"].is_set():
                    _close_card()
                    return
                remaining_ms -= 100
                if remaining_ms <= 0:
                    timer.stop()
                    decide(False)
                    return
                frac = max(0.0, min(1.0, remaining_ms / total_ms))
                timeout_bar.setValue(int(frac * 1000))
                rem_s = math.ceil(remaining_ms / 1000)
                timeout_lbl.setText(f"Auto-deny in {rem_s}s")
                if rem_s <= 5:
                    timeout_lbl.setStyleSheet(f"color: {_RED}; font-size: 11px; font-family: {_FONT}; font-weight: 600;")
                    timeout_bar.setStyleSheet(f"""
                        QProgressBar {{ background: {rgba(_MUTED, 0.4)}; border: none; border-radius: 1.5px; }}
                        QProgressBar::chunk {{ background: {_RED}; border-radius: 1.5px; }}
                    """)

            timer.timeout.connect(_on_tick)
            timer.start(100)

            deny.clicked.connect(lambda: decide(False))
            allow.clicked.connect(lambda: decide(True))

            btn_row.addWidget(timeout_lbl)
            btn_row.addStretch(1)
            btn_row.addWidget(deny)
            btn_row.addWidget(allow)
            card.layout().addLayout(btn_row)
            self._add_card(card)

        def _on_task_done(self, result_text: str):
            """Show result card and wait 10 minutes for the next task."""
            result_text = (result_text or "Task complete ✓").strip()
            self._last_speech = result_text
            self._clear_cards()
            self.set_step_progress(0.0)
            self._slide_in()
            card = ResponseCard(result_text, card_type="response")
            self._add_card(card)
            # Keep the result available for the next command for ten minutes.
            self._schedule_idle_hide(10 * 60 * 1000)
            result_text = (result_text or "Task complete ✓").strip()
            self._last_speech = result_text
            self._clear_cards()
            self._slide_in()
            card = ResponseCard(result_text, card_type="response")
            self._add_card(card)
            # Keep the result available for the next command for ten minutes.
            self._schedule_idle_hide(10 * 60 * 1000)

        def _on_submitted(self, text: str):
            """User typed and pressed enter."""
            user_card = ResponseCard(text, card_type="user")
            self._add_card(user_card)
            try:
                self.command_queue.put_nowait(text)
            except queue.Full:
                pass
            # Immediately hide while processing
            self._slide_out()

        def _on_mic_clicked(self):
            # A deliberate mic click means the user is interacting; keep the
            # pill open until they manually send the captured command.
            self._cancel_idle_hide()
            if self.voice_callback:
                self.voice_callback()
            QTimer.singleShot(150, self._cancel_idle_hide)

        def _on_type_requested(self, text: str):
            """Place a voice transcript in the pill; user must send it."""
            self._cancel_idle_hide()
            self._pill.input_field.setText(text.strip())
            self._pill.input_field.setFocus(Qt.FocusReason.OtherFocusReason)

        # ── Card management ───────────────────────────────────────────────────

        def _add_card(self, card: ResponseCard):
            self._cards.append(card)
            self._cards_layout.addWidget(card)
            self._cards_host.setVisible(True)
            QTimer.singleShot(10, card.animate_in)
            # Limit to 5 visible cards
            while len(self._cards) > 5:
                old = self._cards.pop(0)
                old.deleteLater()
            self._update_window_size()

        def _clear_cards(self):
            for c in self._cards:
                c.deleteLater()
            self._cards.clear()
            self._cards_host.setVisible(False)
            self._update_window_size()

        # ── Slide animations ──────────────────────────────────────────────────

        def _slide_in(self):
            """Appear: anchored to position, growing upward."""
            screen = (self.screen() or QApplication.primaryScreen())
            screen_avail = screen.availableGeometry() if screen else QRect(0, 0, 1920, 1080)
            w = 580
            self.setFixedWidth(w)
            # Activate the layout without asking Qt to resize the top-level
            # window to a long card's unconstrained sizeHint width.
            self.layout().activate()
            h = max(self.sizeHint().height(), self.minimumSizeHint().height())

            if self._custom_pos is not None:
                x = self._custom_pos.x()
                y_final = self._custom_pos.y()
            else:
                x = (screen_avail.width() - w) // 2
                y_final = screen_avail.bottom() - h - 24

            # Boundary clamp
            x = max(screen_avail.left(), min(x, screen_avail.right() - w))
            y_final = max(screen_avail.top(), min(y_final, screen_avail.bottom() - h))

            if self.isVisible() and self.windowOpacity() > 0.5:
                # Already visible — just re-anchor in case height changed
                self.move(x, y_final)
                return

            y_start = min(y_final + 50, screen_avail.bottom() - h)
            self.move(x, y_start)
            self.setWindowOpacity(0.0)
            self.show()

            # Animate position up
            self._anim_pos = QPropertyAnimation(self, b"pos", self)
            self._anim_pos.setDuration(350)
            self._anim_pos.setStartValue(QPoint(x, y_start))
            self._anim_pos.setEndValue(QPoint(x, y_final))
            self._anim_pos.setEasingCurve(QEasingCurve.Type.OutCubic)

            # Animate opacity
            self._anim_op = QPropertyAnimation(self, b"windowOpacity", self)
            self._anim_op.setDuration(280)
            self._anim_op.setStartValue(0.0)
            self._anim_op.setEndValue(1.0)
            self._anim_op.setEasingCurve(QEasingCurve.Type.OutCubic)

            self._anim_pos.start()
            self._anim_op.start()

        def _slide_out(self):
            """Slide downward and fade out."""
            if not self.isVisible() or self.windowOpacity() < 0.05:
                return
            x_cur = self.pos().x()
            y_cur = self.pos().y()

            self._anim_pos_out = QPropertyAnimation(self, b"pos", self)
            self._anim_pos_out.setDuration(260)
            self._anim_pos_out.setStartValue(QPoint(x_cur, y_cur))
            self._anim_pos_out.setEndValue(QPoint(x_cur, y_cur + 55))
            self._anim_pos_out.setEasingCurve(QEasingCurve.Type.InCubic)

            self._anim_op_out = QPropertyAnimation(self, b"windowOpacity", self)
            self._anim_op_out.setDuration(220)
            self._anim_op_out.setStartValue(self.windowOpacity())
            self._anim_op_out.setEndValue(0.0)
            self._anim_op_out.setEasingCurve(QEasingCurve.Type.InCubic)
            self._anim_op_out.finished.connect(self.hide)

            self._anim_pos_out.start()
            self._anim_op_out.start()

        def _schedule_auto_hide(self, ms: int):
            self._cancel_auto_hide()
            self._auto_hide_timer = QTimer(self)
            self._auto_hide_timer.setSingleShot(True)
            self._auto_hide_timer.timeout.connect(self._slide_out)
            self._auto_hide_timer.start(ms)

        def _schedule_idle_hide(self, ms: int):
            self._cancel_idle_hide()
            self._idle_hide_timer = QTimer(self)
            self._idle_hide_timer.setSingleShot(True)
            self._idle_hide_timer.timeout.connect(self._idle_hide)
            self._idle_hide_timer.start(ms)

        def _cancel_idle_hide(self):
            if self._idle_hide_timer:
                self._idle_hide_timer.stop()
                self._idle_hide_timer = None

        def _idle_hide(self):
            self._idle_hide_timer = None
            # Never discard a command that is waiting for manual Send.
            if self._pill.input_field.text().strip():
                return
            self._slide_out()

        def _cancel_auto_hide(self):
            if self._auto_hide_timer:
                self._auto_hide_timer.stop()
                self._auto_hide_timer = None

        def _update_window_size(self):
            """Resize the window, keeping position clamped to screen."""
            screen = (self.screen() or QApplication.primaryScreen())
            screen_avail = screen.availableGeometry() if screen else QRect(0, 0, 1920, 1080)
            self.layout().activate()
            w = 580
            h = max(self.sizeHint().height(), self.minimumSizeHint().height())
            self.resize(w, h)
            if self._custom_pos is not None:
                x = self._custom_pos.x()
                y = self._custom_pos.y()
            else:
                x = (screen_avail.width() - w) // 2
                y = screen_avail.bottom() - h - 24
            # Clamp so it never goes off-screen
            x = max(screen_avail.left(), min(x, screen_avail.right() - w))
            y = max(screen_avail.top(), min(y, screen_avail.bottom() - h))
            self.move(x, y)

        # ── Status polling ────────────────────────────────────────────────────

        def _poll_updates(self):
            if not hasattr(self, '_pill'):
                return
            # Drain update queue
            app = QApplication.instance()
            uq: queue.Queue | None = getattr(app, "ui_queue", None)
            if uq:
                for _ in range(20):
                    try:
                        ev = uq.get_nowait()
                    except queue.Empty:
                        break
                    t = ev.get("type")
                    d = ev.get("data")
                    if t == "amplitude":
                        self._pill.set_amplitude(min(float(d or 0) * 15, 1.0))
                    elif t == "transcript":
                        words = str(d or "").split()
                        text = "…" + " ".join(words[-8:]) if len(words) > 8 else " ".join(words)
                        self._pill.set_transcript(text)
                    elif t == "listening":
                        self._pill.set_listening(bool(d))
                    elif t == "step":
                        try:
                            val = float(d if d is not None else 0.0)
                            self.set_step_progress(val)
                        except (ValueError, TypeError):
                            pass
                    elif t == "approval" and isinstance(d, dict):
                        self._on_approval_needed(d)
                    elif t == "notification" and isinstance(d, dict):
                        self._on_notification(d)
                    elif t in ("done", "idle"):
                        self._pill.set_listening(False)
                        self._pill.set_amplitude(0.0)
                        self.set_step_progress(0.0)

            # Pull speech from status_provider for result cards
            if self.status_provider:
                status = self.status_provider() or {}
                speech = str(status.get("last_speech") or "").strip()
                if speech and speech != self._last_speech:
                    self._last_speech = speech
                    # Show as result card if pill is hidden (task just finished)
                    if not self.isVisible() or self.windowOpacity() < 0.3:
                        self._on_task_done(speech)
                    else:
                        card = ResponseCard(speech, card_type="response")
                        self._add_card(card)
                        self._cancel_idle_hide()

        # ── Drag & Boundary Enforcement & Persistent Position ─────────────

        def _save_position(self):
            try:
                pos_file = Path.home() / ".ice" / "ui_position.json"
                pos_file.parent.mkdir(parents=True, exist_ok=True)
                p = self.pos()
                data = {"x": p.x(), "y": p.y()}
                pos_file.write_text(json.dumps(data, indent=2), encoding="utf-8")
                self._custom_pos = QPoint(p.x(), p.y())
            except Exception as exc:
                logger.warning(f"[FloatingUI] Failed to save position: {exc}")

        def _load_position(self):
            try:
                pos_file = Path.home() / ".ice" / "ui_position.json"
                if pos_file.is_file():
                    data = json.loads(pos_file.read_text(encoding="utf-8"))
                    x = int(data.get("x", 0))
                    y = int(data.get("y", 0))
                    screen = (self.screen() or QApplication.primaryScreen())
                    if screen:
                        geom = screen.availableGeometry()
                        x = max(geom.left(), min(x, geom.right() - 100))
                        y = max(geom.top(), min(y, geom.bottom() - 52))
                    self._custom_pos = QPoint(x, y)
                    self.move(self._custom_pos)
            except Exception as exc:
                logger.warning(f"[FloatingUI] Failed to load position: {exc}")

        def mousePressEvent(self, ev: QMouseEvent):
            if ev.button() == Qt.MouseButton.LeftButton:
                self._drag_pos = ev.globalPosition().toPoint()

        def mouseMoveEvent(self, ev: QMouseEvent):
            if self._drag_pos:
                delta = ev.globalPosition().toPoint() - self._drag_pos
                new_pos = self.pos() + delta
                # Drag boundary enforcement: clamp pos so pill cannot be dragged off-screen
                screen = (self.screen() or QApplication.primaryScreen())
                if screen:
                    geom = screen.availableGeometry()
                    min_x = geom.left()
                    max_x = max(min_x, geom.right() - self.width() + 1)
                    min_y = geom.top()
                    max_y = max(min_y, geom.bottom() - self.height() + 1)
                    clamped_x = max(min_x, min(new_pos.x(), max_x))
                    clamped_y = max(min_y, min(new_pos.y(), max_y))
                    self.move(clamped_x, clamped_y)
                else:
                    self.move(new_pos)
                self._drag_pos = ev.globalPosition().toPoint()

        def mouseReleaseEvent(self, ev: QMouseEvent):
            if self._drag_pos is not None:
                self._drag_pos = None
                self._save_position()

        # ── Public helpers (called from FloatingUI thread-safe wrapper) ────────

        def show_for_voice_safe(self):
            """Called by wake word detection — opens pill + activates mic."""
            self._on_wake()

        def show_full_safe(self):
            """Generic show without auto-mic."""
            self._slide_in()

        def hide_safe(self):
            self._cancel_auto_hide()
            self._slide_out()

        def type_transcript(self, text: str):
            self._pill.input_field.setText(text.strip())
            self._pill.input_field.setFocus(Qt.FocusReason.OtherFocusReason)

        def type_and_submit(self, text: str):
            # Backward-compatible name. Voice transcripts are intentionally not
            # submitted automatically anymore.
            self.type_transcript(text)

        def restore_after_task(self):
            pass  # handled by task_done signal now

        def request_approval(self, *a, **kw): pass  # handled by relay signal


    # ── Thread-safe public wrapper ────────────────────────────────────────────────

    class FloatingUI:
        """Thread-safe wrapper — all Qt calls go through SignalRelay."""

        def __init__(
            self,
            command_queue: queue.Queue,
            status_provider: Callable[[], dict] | None = None,
            voice_callback:  Callable[[], None]  | None = None,
        ) -> None:
            self.command_queue   = command_queue
            self.status_provider = status_provider or (lambda: {})
            self.voice_callback  = voice_callback

            self._update_q: queue.Queue[dict] = queue.Queue(maxsize=200)
            self._app:    "QApplication | None" = None
            self._window: "MainWindow | None"   = None
            self._relay:  "SignalRelay | None"  = None
            self._ready   = threading.Event()
            self._restore_after_task = False

        # ── Qt thread ────────────────────────────────────────────────────────

        def _run(self) -> None:
            try:
                self._app = QApplication.instance() or QApplication([])
                self._app.ui_queue = self._update_q

                self._relay  = SignalRelay()
                self._window = MainWindow(
                    self.command_queue,
                    self.status_provider,
                    self.voice_callback,
                    self._relay,
                )

                if self._window._custom_pos is not None:
                    self._window.move(self._window._custom_pos)
                else:
                    screen = self._app.primaryScreen().geometry()
                    w = 580
                    x = (screen.width() - w) // 2
                    y = screen.height() - 140
                    self._window.setFixedWidth(w)
                    self._window.move(x, y)
                self._window.setWindowOpacity(0.0)
                self._window.hide()

                self._ready.set()
                self._app.exec()

            except Exception as exc:
                logger.error(f"[FloatingUI] Fatal: {exc}")
                self._ready.set()

        # ── Public API ────────────────────────────────────────────────────────

        def start(self) -> None:
            t = threading.Thread(target=self._run, daemon=True, name="ice-floating-ui")
            t.start()
            logger.info("[FloatingUI] Premium PySide6 widget starting…")

        def stop(self) -> None:
            if self._app:
                self._app.quit()

        def show(self) -> None:
            if self._relay:
                self._relay.show_requested.emit() if hasattr(self._relay, 'show_requested') else None
                # Use wake_triggered for backward compat but don't auto-activate mic
                QTimer.singleShot(0, self._window.show_full_safe) if self._window else None

        def show_for_voice(self) -> None:
            """Called when wake word fires — show pill + auto-activate mic."""
            if self._relay:
                self._relay.wake_triggered.emit()

        def dismiss(self) -> None:
            if self._relay:
                self._relay.task_started.emit()

        def hide_for_task(self, timeout_s: float = 1.0) -> bool:
            if not self._ready.wait(timeout=timeout_s) or not self._relay:
                return False
            self._restore_after_task = True
            if hasattr(self._relay, "task_started"):
                self._relay.task_started.emit()
            if hasattr(self._relay, "hide_for_task_requested"):
                done_event = threading.Event()
                self._relay.hide_for_task_requested.emit(done_event)
                return done_event.wait(timeout=timeout_s)
            return True

        def restore_after_task(self, result_text: str = "") -> None:
            if not self._restore_after_task:
                return
            self._restore_after_task = False
            if self._relay:
                if not result_text:
                    try:
                        status = self.status_provider() or {}
                        result_text = str(status.get("last_speech") or "").strip()
                    except Exception:
                        result_text = ""
                # The normal completion speech is picked up by the status
                # poller. Emit only when an explicit result is supplied, or
                # when no speech exists to drive the result card.
                if result_text:
                    self._relay.task_done.emit(result_text)

        def emit(self, event_type: str, data: Any = None) -> None:
            try:
                self._update_q.put_nowait({"type": event_type, "data": data})
            except queue.Full:
                pass

        def set_amplitude(self, amp: float) -> None:
            self.emit("amplitude", amp)

        def set_live_transcript(self, text: str) -> None:
            self.emit("transcript", text)

        def keep_open(self) -> None:
            """Cancel the short wake-only timeout once real speech begins."""
            if self._relay:
                self._relay.interaction_started.emit()

        def set_step_progress(self, step: int | float, total: int | float = 1) -> None:
            frac = max(0.0, min(1.0, float(step) / max(float(total), 1e-6)))
            self.emit("step", frac)
            if self._relay:
                self._relay.step_progress.emit(frac)

        def type_transcript(self, text: str) -> None:
            if not self._ready.wait(timeout=1.0) or not self._window:
                return
            # Must call on Qt thread via timer
            if self._relay:
                self._relay.type_requested.emit(text)

        def type_and_submit(self, text: str) -> None:
            # Compatibility alias; this now only fills the pill.
            self.type_transcript(text)

        def request_approval(
            self,
            action: str,
            params: dict,
            reason: str,
            timeout: float = 60.0,
            timeout_s: float | None = None,
            *,
            done: threading.Event | None = None,
            decision: dict | None = None,
            lock: threading.Lock | None = None,
        ) -> bool:
            if not self._ready.wait(timeout=1.0):
                logger.error(f"[FloatingUI] Approval UI unavailable; denying: {action}")
                return False
            effective_timeout = float(timeout_s if timeout_s is not None else timeout)
            done = done if done is not None else threading.Event()
            decision = decision if decision is not None else {"value": False}
            lock = lock if lock is not None else threading.Lock()
            self.emit("approval", {
                "action": action, "params": params, "reason": reason,
                "timeout": effective_timeout,
                "done": done, "decision": decision, "lock": lock,
            })
            if not done.wait(timeout=effective_timeout + 2.0):
                with lock:
                    if not done.is_set():
                        decision["value"] = False
                        done.set()
                logger.warning(f"[FloatingUI] Approval timed out; denying: {action}")
                return False
            return bool(decision["value"])
