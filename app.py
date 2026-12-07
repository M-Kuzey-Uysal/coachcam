"""CoachCAM UI prototype (PySide6). Windows-first, pure Python.

Run:  python app.py               (webcam 0)
      python app.py --camera 1    (USB camera)
      python app.py --flip        (camera mounted upside down: rotate 180 degrees)
      python app.py --fake        (animated test image, no camera needed)
Keys: F = autofocus on · L = lock focus · [ / ] = fine-tune locked focus · Ctrl+D = dark mode · Ctrl+R = reset demo
"""
from __future__ import annotations

import argparse
import html
import sys
import time
from typing import Any

import cv2
import numpy as np
from PySide6.QtCore import QObject, QRectF, QRunnable, QSettings, Qt, QThread, QThreadPool, QTimer, Signal, Slot
from PySide6.QtGui import QColor, QFont, QIcon, QImage, QKeySequence, QPainter, QPen, QPixmap, QShortcut
from PySide6.QtWidgets import (QApplication, QCheckBox, QComboBox, QFrame, QHBoxLayout, QLabel, QLineEdit,
                               QMainWindow, QProgressBar, QPushButton, QSizePolicy, QSlider, QStackedWidget,
                               QSystemTrayIcon, QTextBrowser, QVBoxLayout, QWidget)

from backend import Backend, FakeVisionBackend, MockBackend
import dialogs
from dialogs import HistoryDialog, parse_clock_input
from pomodoro import BREAK, FOCUS, IDLE, Pomodoro
from presence import PresenceGuard
from vision import fake_scene

ACCENT, INK, MUTED, BG, CARD, RED, GREEN = "#2F6FDE", "#1B2433", "#5B6576", "#F3F4F7", "#FFFFFF", "#D64545", "#2E9E5B"

THEMES = {
    "light": dict(
        bg=BG, card=CARD, border="#E2E5EB", ink=INK, muted=MUTED,
        btn="#EEF1F6", btn_hover="#E3E8F0", btn_border="#DDE2EA", white_btn="#FFFFFF",
        input_bg="#FFFFFF", input_border="#D5DAE3", clock_edit_bg="#F7F9FD", track="#E7EBF2", handle="#C9D0DB",
        toggle_on_bg=INK, toggle_on_ink="#FFFFFF",
        warn_bg="#FFF4E5", warn_border="#F0B45A", warn_ink="#7A4B00", warn_pulse="#FCDDB0",
        info_bg="#EEF1F6", info_border="#DDE2EA", info_ink=INK,
        away_bg="#EAF1FD", away_border="#B8CCF5", away_ink="#1F4FA8",
        ok_bg="#E8F6EE", ok_border="#9AD3B0", ok_ink="#1E6B3F",
        posture_bg="#FDEBD9", posture_border="#E8A060", posture_ink="#8A4B0F", posture_pulse="#F6C99A",
        bubble_coach="#EEF1F6", bubble_coach_ink=INK, table_head="#F3F4F7", select="#DCE6FA"),
    "dark": dict(
        bg="#0F141B", card="#171E28", border="#263040", ink="#E6EAF0", muted="#8D97A8",
        btn="#212A36", btn_hover="#2A3545", btn_border="#323D4E", white_btn="#1C2430",
        input_bg="#1C2430", input_border="#323D4E", clock_edit_bg="#1C2430", track="#263040", handle="#3A4658",
        toggle_on_bg="#E6EAF0", toggle_on_ink="#0F141B",
        warn_bg="#3A2A10", warn_border="#8A6420", warn_ink="#FFD48A", warn_pulse="#5A3F14",
        info_bg="#212A36", info_border="#323D4E", info_ink="#E6EAF0",
        away_bg="#16263F", away_border="#2F4C7E", away_ink="#A9C4F5",
        ok_bg="#123222", ok_border="#2C6B47", ok_ink="#9FE0B9",
        posture_bg="#3A2310", posture_border="#8A5220", posture_ink="#FFC48A", posture_pulse="#5A3416",
        bubble_coach="#212A36", bubble_coach_ink="#E6EAF0", table_head="#1C2430", select="#24395E"),
}


def make_qss(t: dict) -> str:
    return f"""
QMainWindow, QWidget#root, QDialog {{ background: {t['bg']}; }}
QWidget {{ font-family: 'Segoe UI', 'Inter', Arial; color: {t['ink']}; font-size: 14px; }}
QToolTip {{ background: {t['card']}; color: {t['ink']}; border: 1px solid {t['border']}; }}
QFrame#card {{ background: {t['card']}; border: 1px solid {t['border']}; border-radius: 14px; }}
QLabel#title {{ font-size: 20px; font-weight: 700; }}
QLabel#muted {{ color: {t['muted']}; font-size: 12px; }}
QLabel#phase {{ font-size: 13px; font-weight: 700; letter-spacing: 2px; color: {ACCENT}; }}
QLabel#clock {{ font-size: 64px; font-weight: 700; }}
QLabel#stat {{ font-size: 18px; font-weight: 700; }}
QPushButton {{ background: {t['btn']}; border: 1px solid {t['btn_border']}; border-radius: 8px; padding: 7px 14px; }}
QPushButton:hover {{ background: {t['btn_hover']}; }}
QPushButton#primary {{ background: {ACCENT}; color: white; border: none; font-weight: 600; }}
QPushButton#primary:hover {{ background: #2560C7; }}
QPushButton#primary:disabled {{ background: {t['btn_border']}; color: {t['muted']}; }}
QPushButton#small {{ background: {t['white_btn']}; color: {t['muted']}; border-radius: 8px; padding: 4px 10px; font-size: 12px; }}
QPushButton#small:hover {{ color: {RED}; border: 1px solid {RED}; }}
QPushButton#toggle {{ background: {t['white_btn']}; border-radius: 8px; padding: 5px 12px; }}
QPushButton#toggle:checked {{ background: {t['toggle_on_bg']}; color: {t['toggle_on_ink']}; border: 1px solid {t['toggle_on_bg']}; }}
QLabel#clock[editable="true"]:hover {{ color: {ACCENT}; }}
QLineEdit#clockEdit {{ font-size: 64px; font-weight: 700; border: 2px solid {ACCENT}; border-radius: 10px;
                       padding: 0 8px; background: {t['clock_edit_bg']}; }}
QLineEdit#clockEdit[bad="true"] {{ border: 2px solid {RED}; }}
QPushButton#chip {{ background: {t['white_btn']}; border-radius: 14px; padding: 5px 12px; font-size: 12px; }}
QFrame#notif {{ border-radius: 12px; }}
QFrame#notif[kind="danger"] {{ background: {RED}; }}
QFrame#notif[kind="danger"][pulse="true"] {{ background: #A82C2C; }}
QFrame#notif[kind="warn"] {{ background: {t['warn_bg']}; border: 1px solid {t['warn_border']}; }}
QFrame#notif[kind="warn"][pulse="true"] {{ background: {t['warn_pulse']}; }}
QFrame#notif[kind="info"] {{ background: {t['info_bg']}; border: 1px solid {t['info_border']}; }}
QFrame#notif[kind="away"] {{ background: {t['away_bg']}; border: 1px solid {t['away_border']}; }}
QFrame#notif[kind="success"] {{ background: {t['ok_bg']}; border: 1px solid {t['ok_border']}; }}
QFrame#notif[kind="posture"] {{ background: {t['posture_bg']}; border: 1px solid {t['posture_border']}; }}
QFrame#notif[kind="posture"][pulse="true"] {{ background: {t['posture_pulse']}; }}
QFrame#notif QLabel {{ background: transparent; border: none; }}
QFrame#notif[kind="danger"] QLabel {{ color: white; }}
QFrame#notif[kind="warn"] QLabel {{ color: {t['warn_ink']}; }}
QFrame#notif[kind="info"] QLabel {{ color: {t['info_ink']}; }}
QFrame#notif[kind="away"] QLabel {{ color: {t['away_ink']}; }}
QFrame#notif[kind="success"] QLabel {{ color: {t['ok_ink']}; }}
QFrame#notif[kind="posture"] QLabel {{ color: {t['posture_ink']}; }}
QLabel#notifIcon {{ font-size: 20px; }}
QLabel#notifTitle {{ font-weight: 700; font-size: 15px; }}
QPushButton#notifClose {{ background: transparent; border: none; font-size: 16px; padding: 2px 8px; color: {t['muted']}; }}
QFrame#notif[kind="danger"] QPushButton#notifClose {{ color: white; }}
QLineEdit {{ border: 1px solid {t['input_border']}; border-radius: 10px; padding: 9px 12px; background: {t['input_bg']}; }}
QLineEdit:focus {{ border: 1px solid {ACCENT}; }}
QTextBrowser {{ border: none; background: transparent; }}
QProgressBar {{ border: none; background: {t['track']}; border-radius: 4px; height: 8px; }}
QProgressBar::chunk {{ background: {ACCENT}; border-radius: 4px; }}
QScrollBar:vertical {{ background: transparent; width: 8px; margin: 0; }}
QScrollBar::handle:vertical {{ background: {t['handle']}; border-radius: 4px; min-height: 30px; }}
QScrollBar::add-line:vertical, QScrollBar::sub-line:vertical {{ height: 0; }}
QScrollBar::add-page:vertical, QScrollBar::sub-page:vertical {{ background: transparent; }}
QComboBox {{ border: 1px solid {t['input_border']}; border-radius: 8px; padding: 4px 8px; background: {t['input_bg']}; }}
QComboBox QAbstractItemView {{ background: {t['card']}; color: {t['ink']}; selection-background-color: {t['select']};
                               border: 1px solid {t['border']}; }}
QCheckBox {{ spacing: 6px; }}
QCheckBox::indicator {{ width: 16px; height: 16px; border-radius: 4px; border: 1px solid {t['input_border']};
                        background: {t['input_bg']}; }}
QCheckBox::indicator:checked {{ background: {ACCENT}; border: 1px solid {ACCENT}; image: none; }}
QSlider::groove:horizontal {{ height: 6px; background: {t['track']}; border-radius: 3px; }}
QSlider::sub-page:horizontal {{ background: {ACCENT}; border-radius: 3px; }}
QSlider::handle:horizontal {{ background: {t['card']}; border: 2px solid {ACCENT}; width: 14px; margin: -6px 0;
                              border-radius: 9px; }}
QTableWidget {{ background: {t['card']}; gridline-color: {t['border']}; border: 1px solid {t['border']};
                selection-background-color: {t['select']}; selection-color: {t['ink']}; }}
QHeaderView::section {{ background: {t['table_head']}; color: {t['ink']}; border: none;
                        border-bottom: 1px solid {t['border']}; padding: 6px; font-weight: 600; }}
"""


QSS = make_qss(THEMES["light"])


# ------------------------------------------------------------------------------ camera thread
class CameraWorker(QThread):
    frame_ready = Signal(np.ndarray, dict, float)   # annotated frame, status, fps
    camera_error = Signal(str)
    notice = Signal(str, bool)                       # camera message (focus), sticky = stays until replaced

    FOCUS_STEP = 5        # [ / ] change the locked focus by this much

    def __init__(self, backend: Backend, index: int = 0, fake: bool = False, mirror: bool = True,
                 flip180: bool = False):
        super().__init__()
        self.backend, self.index, self.fake, self.mirror = backend, index, fake, mirror
        self.flip180 = flip180                       # camera mounted upside down
        self._running = True
        self._switch_to: int | None = None
        self._af_request = False         # F: autofocus on (keeps adjusting until L)
        self._lock_request = False       # L: freeze the focus where it is
        self._focus_step = 0             # [ / ]: manual fine-tune
        self.locked_focus: float | None = None   # re-applied after a camera reconnect

    def switch_camera(self, index: int) -> None:
        self._switch_to = index

    # UI thread -> camera thread: only set flags; cap.set() is done in the camera thread
    def request_autofocus(self) -> None:
        self._af_request = True

    def request_focus_lock(self) -> None:
        self._lock_request = True

    def request_focus_step(self, direction: int) -> None:
        self._focus_step += direction

    def _handle_autofocus(self, cap) -> None:
        if self._af_request:
            self._af_request, self.locked_focus = False, None
            ok = cap.set(cv2.CAP_PROP_AUTOFOCUS, 1)
            self.notice.emit("Autofocus ON: hold still in your demo position, then press L to lock the focus"
                             if ok else "This camera ignores autofocus commands (turn the lens by hand)", ok)
        if self._lock_request:
            self._lock_request = False
            cap.set(cv2.CAP_PROP_AUTOFOCUS, 0)        # UVC cameras keep the lens where autofocus left it
            value = cap.get(cv2.CAP_PROP_FOCUS)
            self.locked_focus = value
            self.notice.emit(f"Focus locked at {value:.0f}. F = refocus · [ ] = fine-tune", False)
        if self._focus_step:
            step, self._focus_step = self._focus_step, 0
            cap.set(cv2.CAP_PROP_AUTOFOCUS, 0)
            value = max(0.0, cap.get(cv2.CAP_PROP_FOCUS) + step * self.FOCUS_STEP)
            ok = cap.set(cv2.CAP_PROP_FOCUS, value)
            self.locked_focus = cap.get(cv2.CAP_PROP_FOCUS) if ok else self.locked_focus
            self.notice.emit(f"Focus set to {self.locked_focus:.0f}" if ok and self.locked_focus is not None
                             else "This camera does not accept manual focus values", False)

    def stop(self) -> None:
        self._running = False
        self.wait(2000)

    def _open(self, index: int):
        if self.fake:
            return None
        backends = [cv2.CAP_DSHOW, cv2.CAP_MSMF] if sys.platform.startswith("win") else [cv2.CAP_ANY]
        for be in backends:                       # DSHOW opens fastest on most Windows laptops
            cap = cv2.VideoCapture(index, be)
            if cap.isOpened():
                cap.set(cv2.CAP_PROP_FOURCC, cv2.VideoWriter_fourcc(*"MJPG"))   # full fps at 720p over USB
                cap.set(cv2.CAP_PROP_FRAME_WIDTH, 1280)
                cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 720)
                cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)
                if self.locked_focus is None:
                    cap.set(cv2.CAP_PROP_AUTOFOCUS, 1)    # start with autofocus on; L locks it
                else:                                     # reconnect: keep the focus the user locked
                    cap.set(cv2.CAP_PROP_AUTOFOCUS, 0)
                    cap.set(cv2.CAP_PROP_FOCUS, self.locked_focus)
                ok, _ = cap.read()
                if ok:
                    return cap
            cap.release()
        return None

    def _fake_frame(self, t: float) -> np.ndarray:
        return fake_scene(t)[0]

    def run(self) -> None:
        cap = self._open(self.index)
        if cap is None and not self.fake:
            self.camera_error.emit(f"Camera {self.index} not available")
        last, fps = time.perf_counter(), 0.0
        while self._running:
            if self._switch_to is not None:
                if cap is not None:
                    cap.release()
                self.index, self._switch_to = self._switch_to, None
                cap = self._open(self.index)
                if cap is None and not self.fake:
                    self.camera_error.emit(f"Camera {self.index} not available")
            if self.fake:
                frame = self._fake_frame(time.time())
                time.sleep(1 / 30)
            elif cap is None:
                time.sleep(0.5)
                cap = self._open(self.index)      # keep retrying: unplug/replug just works
                continue
            else:
                self._handle_autofocus(cap)
                ok, frame = cap.read()
                if not ok or frame is None:
                    cap.release()
                    cap = None
                    self.camera_error.emit("Camera disconnected, reconnecting...")
                    continue
            if self.flip180 and not self.fake:        # before Focoos, so boxes match the picture
                frame = cv2.flip(frame, -1)
            if self.mirror and not self.fake:
                frame = cv2.flip(frame, 1)
            try:
                frame, status = self.backend.process_frame(frame)
            except Exception as exc:              # a backend bug must never kill the camera
                status = {"state": "ERROR", "info": f"backend error: {exc}"}
            now = time.perf_counter()
            fps = 0.9 * fps + 0.1 / max(1e-3, now - last) if fps else 1 / max(1e-3, now - last)
            last = now
            self.frame_ready.emit(frame, status or {}, fps)
        if cap is not None:
            cap.release()


# ------------------------------------------------------------------------------ chat worker
class ChatSignals(QObject):
    done = Signal(dict)


class ChatJob(QRunnable):
    def __init__(self, backend: Backend, text: str, context: dict):
        super().__init__()
        self.backend, self.text, self.context = backend, text, context
        self.signals = ChatSignals()

    def run(self) -> None:
        try:
            out = self.backend.chat(self.text, self.context) or {}
        except Exception as exc:
            out = {"reply": f"(backend error: {exc})", "actions": []}
        self.signals.done.emit(out)


# ------------------------------------------------------------------------------ widgets
class VideoView(QLabel):
    """Shows frames scaled to fit, with a state chip painted on top."""

    def __init__(self):
        super().__init__()
        self.setAlignment(Qt.AlignCenter)
        self.setMinimumSize(480, 300)
        self.setSizePolicy(QSizePolicy.Expanding, QSizePolicy.Expanding)
        self.setStyleSheet("background:#11161F; border-radius:14px; color:#9AA3B2; font-size:16px;")
        self.setText("Starting camera...")
        self.state, self.timer_text, self.phase = "", "", IDLE
        self.banner, self.banner_until = "", 0.0

    def flash_banner(self, text: str, seconds: float = 3.5) -> None:
        """Red warning strip across the top of the video (phone warnings every 5 s)."""
        self.banner, self.banner_until = text, time.time() + seconds

    def show_frame(self, frame: np.ndarray, state: str, timer_text: str, phase: str,
                   focus_view: bool = False, progress: float = 0.0) -> None:
        if focus_view:
            frame = self._soften(frame)
        rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        h, w = rgb.shape[:2]
        img = QImage(rgb.data, w, h, 3 * w, QImage.Format_RGB888).copy()
        pix = QPixmap.fromImage(img).scaled(self.size(), Qt.KeepAspectRatio, Qt.SmoothTransformation)
        p = QPainter(pix)
        p.setRenderHint(QPainter.Antialiasing)
        color = {"FOCUS": ACCENT, "BREAK": GREEN, "DISTRACTED": RED, "SLOUCH": "#D9822B", "AWAY": "#8A94A6",
                 "LOADING": "#C98A12", "ERROR": RED}.get(state, "#8A94A6")
        if focus_view:
            self._focus_overlay(p, pix.width(), pix.height(), timer_text, phase, progress)
            self._chip(p, 14, 14, f"  {state or 'IDLE'}  ", QColor(color))
            self._chip(p, 14, pix.height() - 44, "  Camera hidden · still detecting locally  ", QColor(0, 0, 0, 150))
        else:
            self._chip(p, 14, 14, f"  {state or 'IDLE'}  {timer_text}  ", QColor(color))
            self._chip(p, 14, pix.height() - 44, "  LOCAL  ·  no frames saved  ", QColor(0, 0, 0, 150))
        if self.banner and time.time() < self.banner_until:
            self._banner(p, pix.width(), self.banner)
        p.end()
        self.setPixmap(pix)

    @staticmethod
    def _soften(frame: np.ndarray) -> np.ndarray:
        """Focus view: the camera image is hidden completely (solid dark, same colour as the video panel).
        Detection keeps running in the background; only the timer ring is drawn on top."""
        return np.full_like(frame, (31, 22, 17))          # BGR of #11161F

    @staticmethod
    def _focus_overlay(p: QPainter, w: int, h: int, timer_text: str, phase: str, progress: float) -> None:
        r = int(min(w, h) * 0.30)
        cx, cy = w // 2, int(h * 0.47)
        rect = QRectF(cx - r, cy - r, 2 * r, 2 * r)
        ring = max(8, r // 14)
        p.setPen(QPen(QColor(255, 255, 255, 38), ring, Qt.SolidLine, Qt.RoundCap))
        p.drawEllipse(rect)
        col = QColor(GREEN if phase == BREAK else ACCENT)
        if progress > 0:
            p.setPen(QPen(col, ring, Qt.SolidLine, Qt.RoundCap))
            p.drawArc(rect, 90 * 16, -int(360 * 16 * min(1.0, progress)))
        p.setPen(QColor(255, 255, 255, 170))
        p.setFont(QFont("Segoe UI", max(10, r // 11), QFont.Bold))
        name = {FOCUS: "FOCUS", BREAK: "BREAK", IDLE: "READY"}.get(phase, "")
        p.drawText(QRectF(cx - r, cy - r * 0.62, 2 * r, r * 0.3), Qt.AlignCenter, name)
        p.setPen(QColor("white"))
        p.setFont(QFont("Segoe UI", max(18, r // 3), QFont.Bold))
        p.drawText(QRectF(cx - r, cy - r * 0.35, 2 * r, r * 0.7), Qt.AlignCenter, timer_text or "--:--")
        p.setPen(QColor(255, 255, 255, 150))
        p.setFont(QFont("Segoe UI", max(9, r // 16)))
        line = "Eyes on your work. I'll tell you when to rest." if phase != BREAK else \
            "Break time. Look away from the screen."
        p.drawText(QRectF(0, cy + r + ring + 14, w, 30), Qt.AlignCenter, line)

    @staticmethod
    def _banner(p: QPainter, w: int, text: str) -> None:
        p.setFont(QFont("Segoe UI", 13, QFont.Bold))
        tw = min(w - 40, p.fontMetrics().horizontalAdvance(text) + 48)
        x, y = (w - tw) // 2, 56
        p.setPen(Qt.NoPen)
        p.setBrush(QColor(RED))
        p.drawRoundedRect(x, y, tw, 44, 12, 12)
        p.setPen(QColor("white"))
        p.drawText(x, y, tw, 44, Qt.AlignCenter, "⚠  " + text)

    @staticmethod
    def _chip(p: QPainter, x: int, y: int, text: str, color: QColor) -> None:
        f = QFont("Segoe UI", 11, QFont.Bold)
        p.setFont(f)
        w = p.fontMetrics().horizontalAdvance(text) + 8
        p.setPen(Qt.NoPen)
        p.setBrush(color)
        p.drawRoundedRect(x, y, w, 30, 15, 15)
        p.setPen(QColor("white"))
        p.drawText(x, y, w, 30, Qt.AlignCenter, text)


class ClickLabel(QLabel):
    clicked = Signal()

    def mousePressEvent(self, e):
        self.clicked.emit()
        super().mousePressEvent(e)


class ClockEdit(QLineEdit):
    """In-place editor for the big clock. Enter applies, Esc cancels."""
    cancelled = Signal()

    def keyPressEvent(self, e):
        if e.key() == Qt.Key_Escape:
            self.cancelled.emit()
            return
        super().keyPressEvent(e)

    def focusOutEvent(self, e):
        super().focusOutEvent(e)
        self.cancelled.emit()


class NotificationBar(QFrame):
    """Notification strip at the top of the window: live phone status, coach nudges.
    kind: "danger" (red), "warn" (amber), "info" (grey). key groups updates of the same topic
    (e.g. "phone"); a dismissed key stays hidden until that topic clears."""

    ICONS = {"danger": "📵", "warn": "⚠", "info": "ℹ", "away": "🚶", "success": "✔", "posture": "🪑"}

    def __init__(self):
        super().__init__()
        self.setObjectName("notif")
        self.setFixedHeight(56)
        lay = QHBoxLayout(self)
        lay.setContentsMargins(16, 6, 8, 6)
        lay.setSpacing(12)
        self.icon, self.title, self.text = QLabel(), QLabel(), QLabel()
        self.icon.setObjectName("notifIcon")
        self.title.setObjectName("notifTitle")
        self.text.setWordWrap(True)
        close = QPushButton("✕")
        close.setObjectName("notifClose")
        close.setCursor(Qt.PointingHandCursor)
        close.setToolTip("Dismiss")
        close.clicked.connect(self.dismiss)
        lay.addWidget(self.icon)
        lay.addWidget(self.title)
        lay.addWidget(self.text, 1)
        lay.addWidget(close)
        self.key, self.dismissed = "", set()
        self._hide_timer = QTimer(self)
        self._hide_timer.setSingleShot(True)
        self._hide_timer.timeout.connect(self.clear)
        self.setVisible(False)

    def show_note(self, kind: str, title: str, text: str, key: str = "", timeout_s: float | None = None) -> None:
        if key and key in self.dismissed:
            return
        if self.property("kind") != kind:
            self.setProperty("kind", kind)
            self._repolish()
        self.key = key
        self.icon.setText(self.ICONS.get(kind, ""))
        self.title.setText(title)
        self.text.setText(text)
        self.setVisible(True)
        if timeout_s:
            self._hide_timer.start(int(timeout_s * 1000))
        else:
            self._hide_timer.stop()

    def pulse(self) -> None:
        """Short darker flash, used with the beep for the repeated phone warning."""
        self.setProperty("pulse", True)
        self._repolish()
        QTimer.singleShot(450, lambda: (self.setProperty("pulse", False), self._repolish()))

    def clear(self, key: str | None = None) -> None:
        """Hide the bar (only if it shows `key`, when given). Clearing a key re-enables it."""
        if key is not None:
            self.dismissed.discard(key)
            if self.key != key:
                return
        self.key = ""
        self.setVisible(False)

    def dismiss(self) -> None:
        if self.key:
            self.dismissed.add(self.key)
        self.key = ""
        self.setVisible(False)

    def _repolish(self) -> None:
        for w in (self, *self.findChildren(QWidget)):
            w.style().unpolish(w)
            w.style().polish(w)


def card() -> QFrame:
    f = QFrame()
    f.setObjectName("card")
    return f


def label(text: str, name: str | None = None) -> QLabel:
    lb = QLabel(text)
    if name:
        lb.setObjectName(name)
    return lb


# ------------------------------------------------------------------------------ main window
class MainWindow(QMainWindow):
    GREETING = "Hi! How do you want to work today? Try <b>Pomodoro 25-10</b>."

    def __init__(self, backend: Backend, camera_index: int = 0, fake: bool = False, flip180: bool = False,
                 mirror: bool = True):
        super().__init__()
        self.backend = backend
        self.timer = Pomodoro(25, 5)
        self.presence = PresenceGuard()          # auto-pause when nobody is at the desk
        self.pool = QThreadPool.globalInstance()
        self.rules: list[str] = []
        self.status: dict[str, Any] = {}
        self.setWindowTitle("CoachCAM")
        self.resize(1360, 820)

        root = QWidget()
        root.setObjectName("root")
        self.setCentralWidget(root)
        outer = QVBoxLayout(root)
        outer.setContentsMargins(18, 14, 18, 18)
        outer.setSpacing(12)

        # top bar
        top = QHBoxLayout()
        top.addWidget(label("CoachCAM", "title"))
        top.addWidget(label("the desk coach that explains itself", "muted"))
        top.addStretch(1)
        self.cam_box = QComboBox()
        self.cam_box.addItems(["Camera 0 (built-in)", "Camera 1 (USB)", "Camera 2"])
        self.cam_box.setCurrentIndex(min(camera_index, 2))
        self.cam_box.currentIndexChanged.connect(self.on_camera_changed)
        self.mirror_box = QCheckBox("Mirror")
        self.mirror_box.setChecked(mirror)
        self.mirror_box.toggled.connect(lambda v: setattr(self.cam, "mirror", v))
        self.flip_box = QCheckBox("Flip 180°")
        self.flip_box.setChecked(flip180)
        self.flip_box.setToolTip("Camera mounted upside down")
        self.flip_box.toggled.connect(lambda v: setattr(self.cam, "flip180", v))
        self.af_btn = QPushButton("Autofocus (F)")
        self.af_btn.setObjectName("small")
        self.af_btn.setToolTip("Turn autofocus on. Hold still in your demo position, then press L to lock it.")
        self.af_btn.clicked.connect(self.autofocus)
        self.lock_btn = QPushButton("Lock focus (L)")
        self.lock_btn.setObjectName("small")
        self.lock_btn.setToolTip("Freeze the focus where it is now. [ and ] fine-tune it afterwards.")
        self.lock_btn.clicked.connect(self.lock_focus)
        # single-letter shortcuts: typing in the chat box still works (the text box keeps the key)
        QShortcut(QKeySequence("F"), self, activated=self.autofocus)
        QShortcut(QKeySequence("L"), self, activated=self.lock_focus)
        QShortcut(QKeySequence("["), self, activated=lambda: self.cam.request_focus_step(-1))
        QShortcut(QKeySequence("]"), self, activated=lambda: self.cam.request_focus_step(+1))
        top.addWidget(self.cam_box)
        top.addWidget(self.mirror_box)
        top.addWidget(self.flip_box)
        top.addWidget(self.af_btn)
        top.addWidget(self.lock_btn)
        self.settings = QSettings("CoachCAM", "CoachCAM")
        self.dark_btn = QPushButton("☾  Dark mode")
        self.dark_btn.setObjectName("toggle")
        self.dark_btn.setCheckable(True)
        self.dark_btn.setToolTip("Switch between light and dark mode (Ctrl+D). Remembered for next time.")
        self.dark_btn.toggled.connect(self.apply_theme)
        QShortcut(QKeySequence("Ctrl+D"), self, activated=self.dark_btn.toggle)
        top.addSpacing(8)
        top.addWidget(self.dark_btn)
        self.reset_demo_btn = QPushButton("↺ Reset demo")
        self.reset_demo_btn.setObjectName("small")
        self.reset_demo_btn.setToolTip("Clear timer, stats, rules and chat for a fresh demo (Ctrl+R)")
        self.reset_demo_btn.clicked.connect(self.reset_demo)
        top.addSpacing(8)
        top.addWidget(self.reset_demo_btn)
        QShortcut(QKeySequence("Ctrl+R"), self, activated=self.reset_demo)
        outer.addLayout(top)
        self.notif = NotificationBar()
        outer.addWidget(self.notif)
        self.tray = self._make_tray()

        body = QHBoxLayout()
        body.setSpacing(14)
        outer.addLayout(body, 1)

        # left: camera
        left = QVBoxLayout()
        self.video = VideoView()
        left.addWidget(self.video, 1)
        ctrl = QHBoxLayout()
        self.box_cb, self.pose_cb = QCheckBox("Boxes + %"), QCheckBox("Pose points")
        for cb, key in ((self.box_cb, "show_boxes"), (self.pose_cb, "show_pose")):
            cb.setChecked(True)
            cb.toggled.connect(lambda v, k=key: self.backend.set_option(k, v))
            ctrl.addWidget(cb)
        ctrl.addSpacing(12)
        ctrl.addWidget(label("Min confidence", "muted"))
        self.thr = QSlider(Qt.Horizontal)
        self.thr.setRange(10, 90)
        self.thr.setValue(40)
        self.thr.setFixedWidth(160)
        self.thr_lbl = label("40%", "muted")
        self.thr.valueChanged.connect(self.on_threshold)
        ctrl.addWidget(self.thr)
        ctrl.addWidget(self.thr_lbl)
        ctrl.addStretch(1)
        self.focus_btn = QPushButton("◐  Focus view")
        self.focus_btn.setObjectName("toggle")
        self.focus_btn.setCheckable(True)
        self.focus_btn.setToolTip("Hide the camera image to avoid distraction. Detection keeps running.")
        ctrl.addWidget(self.focus_btn)
        left.addLayout(ctrl)
        self.cam_info = label("", "muted")
        self.cam_info.setWordWrap(True)
        left.addWidget(self.cam_info)
        body.addLayout(left, 3)

        # right column
        right = QVBoxLayout()
        right.setSpacing(14)
        body.addLayout(right, 2)

        # timer card
        tcard = card()
        tl = QVBoxLayout(tcard)
        tl.setContentsMargins(20, 16, 20, 16)
        row = QHBoxLayout()
        self.phase_lbl = label("READY", "phase")
        self.cycle_lbl = label("", "muted")
        row.addWidget(self.phase_lbl)
        row.addStretch(1)
        row.addWidget(self.cycle_lbl)
        tl.addLayout(row)
        self.clock_lbl = ClickLabel("25:00")
        self.clock_lbl.setObjectName("clock")
        self.clock_lbl.clicked.connect(self.start_clock_edit)
        self.clock_edit = ClockEdit()
        self.clock_edit.setObjectName("clockEdit")
        self.clock_edit.returnPressed.connect(self.apply_clock_edit)
        self.clock_edit.cancelled.connect(self.cancel_clock_edit)
        self.clock_stack = QStackedWidget()
        self.clock_stack.addWidget(self.clock_lbl)
        self.clock_stack.addWidget(self.clock_edit)
        self.clock_stack.setFixedHeight(96)
        tl.addWidget(self.clock_stack)
        self.progress = QProgressBar()
        self.progress.setRange(0, 1000)
        self.progress.setTextVisible(False)
        self.progress.setFixedHeight(8)
        tl.addWidget(self.progress)
        self.plan_lbl = label("Pomodoro 25 / 5", "muted")
        tl.addWidget(self.plan_lbl)
        btns = QHBoxLayout()
        self.start_btn = QPushButton("Start")
        self.start_btn.setObjectName("primary")
        self.start_btn.clicked.connect(self.on_start_pause)
        skip_btn, reset_btn = QPushButton("Skip"), QPushButton("Reset")
        skip_btn.clicked.connect(lambda: self.apply_actions([{"type": "skip"}]))
        reset_btn.clicked.connect(lambda: self.apply_actions([{"type": "reset"}]))
        hist_btn = QPushButton("History")
        hist_btn.setToolTip("Timeline of your focus blocks and breaks")
        hist_btn.clicked.connect(self.open_history)
        for b in (self.start_btn, skip_btn, reset_btn, hist_btn):
            btns.addWidget(b)
        tl.addLayout(btns)
        stats = QHBoxLayout()
        self.stat_focus, self.stat_breaks, self.stat_rules = (label("0 min", "stat"), label("0", "stat"),
                                                              label("0", "stat"))
        for title, w in (("Focused today", self.stat_focus), ("Breaks", self.stat_breaks),
                         ("Rules", self.stat_rules)):
            col = QVBoxLayout()
            col.addWidget(label(title, "muted"))
            col.addWidget(w)
            stats.addLayout(col)
        tl.addSpacing(6)
        tl.addLayout(stats)
        right.addWidget(tcard)

        # chat card
        ccard = card()
        cl = QVBoxLayout(ccard)
        cl.setContentsMargins(16, 14, 16, 14)
        head = QHBoxLayout()
        head.addWidget(label("Coach", "title"))
        self.backend_lbl = label(f"model: {getattr(backend, 'name', 'backend')}", "muted")
        head.addStretch(1)
        head.addWidget(self.backend_lbl)
        cl.addLayout(head)
        self.chat = QTextBrowser()
        self.chat.setOpenExternalLinks(False)
        cl.addWidget(self.chat, 1)
        chips = QHBoxLayout()
        for text in ("Pomodoro 25-5", "Pomodoro 50-10", "Take a 5 min break", "Session report"):
            b = QPushButton(text)
            b.setObjectName("chip")
            b.clicked.connect(lambda _=False, t=text: self.send(t))
            chips.addWidget(b)
        chips.addStretch(1)
        cl.addLayout(chips)
        inp = QHBoxLayout()
        self.input = QLineEdit()
        self.input.setPlaceholderText('Tell the coach how you want to work, e.g. "Pomodoro 25-10"')
        self.input.returnPressed.connect(lambda: self.send(self.input.text()))
        self.send_btn = QPushButton("Send")
        self.send_btn.setObjectName("primary")
        self.send_btn.clicked.connect(lambda: self.send(self.input.text()))
        inp.addWidget(self.input, 1)
        inp.addWidget(self.send_btn)
        cl.addLayout(inp)
        right.addWidget(ccard, 1)

        self.messages: list[tuple[str, str]] = []
        self.thinking = False
        self.add_message("coach", self.GREETING)

        # camera + timer loop
        self.cam = CameraWorker(backend, camera_index, fake, mirror=mirror, flip180=flip180)
        self.cam.frame_ready.connect(self.on_frame)
        self.cam.camera_error.connect(self.on_camera_error)
        self.cam.notice.connect(self.on_camera_notice)
        self.cam_notice = ""
        self.cam.start()
        self.ui_timer = QTimer(self)
        self.ui_timer.timeout.connect(self.on_tick)
        self.ui_timer.start(200)
        self.theme = THEMES["light"]
        dark = self.settings.value("dark_mode", False, type=bool)
        self.dark_btn.setChecked(dark)                  # toggled -> apply_theme (only fires if it changes)
        self.apply_theme(dark)
        self.refresh_timer()

    # -------------------------------------------------------------- chat
    def add_message(self, who: str, text_html: str) -> None:
        self.messages.append((who, text_html))
        self.render_chat()

    def apply_theme(self, dark: bool) -> None:
        """Light / dark mode: whole-app stylesheet, chat bubbles, History colours. Saved in QSettings."""
        self.theme = THEMES["dark" if dark else "light"]
        app = QApplication.instance()
        if app is not None:
            app.setStyleSheet(make_qss(self.theme))
        dialogs.set_theme(dark)
        self.dark_btn.setText("☀  Light mode" if dark else "☾  Dark mode")
        self.settings.setValue("dark_mode", bool(dark))
        self.notif._repolish()
        self.render_chat()

    def render_chat(self) -> None:
        t = getattr(self, "theme", THEMES["light"])
        rows = []
        for who, text in self.messages[-60:]:
            if who == "user":
                rows.append(f'<table width="100%" cellspacing="0" cellpadding="0"><tr><td width="22%"></td>'
                            f'<td align="right"><table cellpadding="9" style="background:{ACCENT}; color:white;">'
                            f'<tr><td>{text}</td></tr></table></td></tr></table><br>')
            elif who == "alert":
                rows.append(f'<table width="100%" cellpadding="9" style="background:{t["warn_bg"]}; '
                            f'color:{t["warn_ink"]};"><tr><td><b>Coach nudge</b><br>{text}</td></tr></table><br>')
            else:
                rows.append(f'<table width="100%" cellspacing="0" cellpadding="0"><tr><td>'
                            f'<table cellpadding="9" style="background:{t["bubble_coach"]}; '
                            f'color:{t["bubble_coach_ink"]};"><tr><td>{text}</td></tr></table>'
                            f'</td><td width="22%"></td></tr></table><br>')
        if self.thinking:
            rows.append(f'<span style="color:{t["muted"]};">Coach is thinking…</span>')
        self.chat.setHtml("".join(rows))
        self.chat.verticalScrollBar().setValue(self.chat.verticalScrollBar().maximum())

    def context(self) -> dict:
        v = self.timer.view()
        return {"timer": {"phase": v.phase, "remaining": v.mmss, "running": v.running,
                          "focus_min": self.timer.focus_s / 60, "break_min": self.timer.break_s / 60},
                "stats": {"focus_min": int(self.timer.focus_done_s // 60), "breaks": self.timer.breaks_done,
                          "rules": list(self.rules)},
                "vision": dict(self.status)}

    def send(self, text: str) -> None:
        text = text.strip()
        if not text or self.thinking:
            return
        self.input.clear()
        self.add_message("user", html.escape(text))
        self.thinking = True
        self.send_btn.setEnabled(False)
        self.render_chat()
        job = ChatJob(self.backend, text, self.context())
        job.signals.done.connect(self.on_reply)
        self.pool.start(job)

    @Slot(dict)
    def on_reply(self, out: dict) -> None:
        self.thinking = False
        self.send_btn.setEnabled(True)
        self.apply_actions(out.get("actions") or [])
        if out.get("reply"):
            self.add_message("coach", html.escape(out["reply"]))
        else:
            self.render_chat()

    def apply_actions(self, actions: list[dict]) -> None:
        if any(a.get("type") in ("set_pomodoro", "start", "pause", "reset", "skip", "break") for a in actions):
            self._manual_timer_control()
        for a in actions:
            t = a.get("type")
            if t == "set_pomodoro":
                self.timer.configure(float(a.get("focus_min", 25)), float(a.get("break_min", 5)))
                if a.get("start", True):
                    self.timer.start()
            elif t == "start":
                self.timer.start()
            elif t == "pause":
                self.timer.pause()
            elif t == "reset":
                self.timer.reset()
            elif t == "skip":
                self.timer.skip()
            elif t == "break":
                self.timer.start_break(a.get("minutes"))
            elif t == "add_rule":
                self.rules.append(a.get("text", "rule"))
            elif t == "recalibrate":
                self.backend.set_option("recalibrate", True)
        self.refresh_timer()

    # -------------------------------------------------------------- dialogs
    def start_clock_edit(self) -> None:
        if self.timer.running:
            return                      # editable only while stopped or paused
        v = self.timer.view()
        self.clock_edit.setPlaceholderText("25/5" if v.phase == IDLE else "mm:ss")
        self.clock_edit.setText(v.mmss)
        self.clock_edit.setProperty("bad", False)
        self.clock_edit.style().polish(self.clock_edit)
        self.clock_stack.setCurrentWidget(self.clock_edit)
        self.clock_edit.setFocus()
        self.clock_edit.selectAll()

    def apply_clock_edit(self) -> None:
        parsed = parse_clock_input(self.clock_edit.text())
        if parsed is None:
            self.clock_edit.setProperty("bad", True)     # red border, stay in edit mode
            self.clock_edit.style().polish(self.clock_edit)
            return
        if "focus_min" in parsed:                        # "50/10": new plan
            self.timer.configure(parsed["focus_min"], parsed["break_min"])
        elif self.timer.phase == IDLE:                   # "45" or "0:10" before starting: focus length
            self.timer.configure(parsed["seconds"] / 60, self.timer.break_s / 60)
        else:                                            # paused: time left in this phase
            self.timer.set_remaining(parsed["seconds"])
        self.clock_stack.setCurrentWidget(self.clock_lbl)
        self.refresh_timer()

    def cancel_clock_edit(self) -> None:
        if self.clock_stack.currentWidget() is self.clock_edit:
            self.clock_stack.setCurrentWidget(self.clock_lbl)

    def open_history(self) -> None:
        HistoryDialog(self.timer, self).exec()

    # -------------------------------------------------------------- demo reset
    def reset_demo(self) -> None:
        """One click back to a clean start: timer, stats, rules, chat and view settings."""
        self.cancel_clock_edit()
        self.timer = Pomodoro(25, 5)
        self.presence.reset()
        self.rules.clear()
        self.messages.clear()
        self.thinking = False
        self.send_btn.setEnabled(True)
        self.input.clear()
        self.thr.setValue(40)
        self.box_cb.setChecked(True)
        self.pose_cb.setChecked(True)
        self.focus_btn.setChecked(False)
        self.backend.set_option("reset", True)      # lets a real backend clear its own counters too
        self.notif.dismissed.clear()
        self.notif.clear()
        self.add_message("coach", self.GREETING)
        self.refresh_timer()

    # -------------------------------------------------------------- timer
    def on_start_pause(self) -> None:
        self.apply_actions([{"type": "pause" if self.timer.running else "start"}])

    def _manual_timer_control(self) -> None:
        """The user took over (button or chat): forget any auto-pause."""
        if self.presence.auto_paused or self.notif.key == "away":
            self.notif.clear("away")
        self.presence.reset()

    def update_presence(self, status: dict) -> None:
        """Nobody in frame for 3 s -> pause the focus timer; back for 5 s -> resume where it stopped."""
        state = status.get("state")
        if state in (None, "LOADING", "ERROR"):
            return                                   # no real vision yet: never auto-pause
        v = self.timer.view()
        g = self.presence
        ev = g.update(present=state != "AWAY", can_pause=v.running and v.phase == FOCUS)
        if ev in ("pause", "resume"):
            self.notif.dismissed.discard("away")    # a new away episode is shown even if the last was dismissed
        if ev == "pause":
            self.timer.pause(note="away", rewind_s=g.LEAVE_S)   # give back the 3 s spent making sure
            self.refresh_timer()
        if ev in ("pause", "cancel"):
            self.notif.show_note("away", "You left the desk",
                                 f"Focus timer paused at {self.timer.view().mmss}. "
                                 f"It resumes {g.RETURN_S:.0f} s after you're back.", key="away")
        elif g.state == "returning":
            self.notif.show_note("success", "Welcome back",
                                 f"Resuming the timer in {g.countdown()} s...", key="away")
        elif ev == "resume":
            away = int(g.away_s())
            self.timer.start()
            self.refresh_timer()
            self.notif.show_note("success", "Timer resumed",
                                 f"You were away {away // 60} min {away % 60:02d} s. "
                                 f"Picking up at {self.timer.view().mmss}.", key="away", timeout_s=4)
            self.add_message("coach", html.escape(
                f"Welcome back! I paused the timer while you were away ({away // 60} min {away % 60:02d} s) "
                f"and resumed it at {self.timer.view().mmss}."))

    def on_tick(self) -> None:
        new_phase = self.timer.tick()
        if new_phase == BREAK:
            self.notify(f"Focus block done. Take a {int(self.timer.break_s // 60)} min break: "
                        f"stand up, look far away, drink water.")
        elif new_phase == FOCUS:
            self.notify("Break over. Back to focus, you've got this.")
        self.refresh_timer()

    def notify(self, text: str, bar: bool = True, title: str = "Coach nudge") -> None:
        """Chat nudge + beep + notification bar; a Windows notification too when the window is in the background."""
        self.add_message("alert", html.escape(text))
        QApplication.beep()
        QApplication.alert(self)          # flashes the taskbar icon on Windows
        if bar and self.notif.key not in ("phone", "away", "posture"):   # live bars have priority
            self.notif.show_note("warn", title, text, key="nudge", timeout_s=10)
        self.toast(title, text)

    def toast(self, title: str, text: str) -> None:
        if self.tray is not None and not self.isActiveWindow():
            self.tray.showMessage(title, text, QSystemTrayIcon.Warning, 6000)

    def _make_tray(self):
        if not QSystemTrayIcon.isSystemTrayAvailable():
            return None
        pix = QPixmap(64, 64)
        pix.fill(Qt.transparent)
        p = QPainter(pix)
        p.setRenderHint(QPainter.Antialiasing)
        p.setBrush(QColor(ACCENT))
        p.setPen(Qt.NoPen)
        p.drawEllipse(4, 4, 56, 56)
        p.setPen(QColor("white"))
        p.setFont(QFont("Segoe UI", 26, QFont.Bold))
        p.drawText(pix.rect(), Qt.AlignCenter, "C")
        p.end()
        icon = QIcon(pix)
        self.setWindowIcon(icon)
        tray = QSystemTrayIcon(icon, self)
        tray.setToolTip("CoachCAM")
        tray.messageClicked.connect(lambda: (self.showNormal(), self.raise_(), self.activateWindow()))
        tray.show()
        return tray

    def update_phone_bar(self, status: dict, on_break: bool) -> None:
        """Live phone status from the backend (scene.phone, see phone_monitor.py)."""
        ph = (status.get("scene") or {}).get("phone") or {}
        st = None if on_break else ph.get("state")
        secs, reason = ph.get("in_hand_s", 0), ph.get("reason", "")
        title = f"Distracted: Phone in Hand · {secs} s"
        if st == "tracking" and ph.get("distracted"):
            self.notif.show_note("warn", title, f"Checking with Gemma in {ph.get('check_in_s', 0)} s. "
                                                f"A phone lying on the desk is fine.", key="phone")
        elif st == "verifying" and ph.get("rechecking"):     # Gemma said "not using" before: stay calm
            self.notif.show_note("info", "Phone near your hand, not in use",
                                 f"Gemma: {reason}. Checking again...", key="phone")
        elif st == "verifying":
            self.notif.show_note("warn", title, "Checking the camera photo with Gemma...", key="phone")
        elif st == "confirmed":
            who = "Gemma" if ph.get("verified_by_gemma") else "Camera"
            self.notif.show_note("danger", title, f"{who}: {reason}. Put it down to clear this.", key="phone")
        elif st == "rejected":
            self.notif.show_note("info", "Phone near your hand, not in use",
                                 f"Gemma: {reason}. Not counted as a distraction.", key="phone")
        elif self.notif.key == "phone" or "phone" in self.notif.dismissed:
            self.notif.clear("phone")         # phone put down (or break): hide and re-arm

    def update_posture_bar(self, status: dict, on_break: bool) -> None:
        """Orange bar while a slouch lasts past the alert threshold (scene.posture, see session.py)."""
        po = (status.get("scene") or {}).get("posture") or {}
        if not on_break and po.get("state") == "slouch" and po.get("warned"):
            if self.notif.key not in ("phone", "away"):      # phone and away bars win
                self.notif.show_note("posture", f"Slouching · {po.get('slouch_run_s', 0)} s",
                                     f"Your head is at {po.get('pct_of_upright', 0)}% of your upright height. "
                                     f"Sit back, shoulders down, chin up.", key="posture")
        elif self.notif.key == "posture" or "posture" in self.notif.dismissed:
            self.notif.clear("posture")       # sat up (or break): hide and re-arm

    def refresh_timer(self) -> None:
        v = self.timer.view()
        self.clock_lbl.setText(v.mmss)
        editable = not v.running
        if self.clock_lbl.property("editable") != editable:
            self.clock_lbl.setProperty("editable", editable)
            self.clock_lbl.style().polish(self.clock_lbl)
            self.clock_lbl.setCursor(Qt.IBeamCursor if editable else Qt.ArrowCursor)
            self.clock_lbl.setToolTip("Click to type a time: 45, 12:30, or 50/10 for focus/break"
                                      if editable else "Pause the timer to edit the time")
        self.progress.setValue(int(v.progress * 1000))
        names = {IDLE: "READY", FOCUS: "FOCUS", BREAK: "BREAK"}
        paused = "  ·  AWAY" if self.presence.auto_paused else "  ·  PAUSED"
        self.phase_lbl.setText(names[v.phase] + ("" if v.running or v.phase == IDLE else paused))
        self.phase_lbl.setStyleSheet(f"color:{GREEN if v.phase == BREAK else ACCENT};")
        self.cycle_lbl.setText(f"cycle {v.cycle}" if v.cycle else "")
        def m(sec: float) -> str:
            return f"{sec / 60:g}" if sec % 60 == 0 else f"{int(sec) // 60}:{int(sec) % 60:02d}"
        if self.clock_stack.currentWidget() is self.clock_edit:
            hint = "focus length, or 50/10 for focus/break" if v.phase == IDLE else "time left in this phase"
            self.plan_lbl.setText(f"Type {hint} · Enter to apply · Esc to cancel")
        else:
            self.plan_lbl.setText(f"Pomodoro {m(self.timer.focus_s)} / {m(self.timer.break_s)}")
        self.start_btn.setText("Pause" if v.running else ("Start" if v.phase == IDLE else "Resume"))
        self.stat_focus.setText(f"{int(self.timer.focus_done_s // 60)} min")
        self.stat_breaks.setText(str(self.timer.breaks_done))
        self.stat_rules.setText(str(len(self.rules)))
        self.setWindowTitle(f"{v.mmss} · CoachCAM" if v.running else "CoachCAM")

    # -------------------------------------------------------------- camera
    @Slot(np.ndarray, dict, float)
    def on_frame(self, frame: np.ndarray, status: dict, fps: float) -> None:
        self.status = status
        v = self.timer.view()
        on_break = v.phase == BREAK
        self.update_presence(status)
        v = self.timer.view()                             # may have been paused/resumed just now
        self.update_phone_bar(status, on_break)
        self.update_posture_bar(status, on_break)
        if status.get("warning") and not on_break:        # phone / slouch continues: bar flash + beep every 5 s
            self.notif.pulse()
            QApplication.beep()
        state = status.get("state") or {FOCUS: "FOCUS", BREAK: "BREAK", IDLE: "IDLE"}[v.phase]
        if v.phase == BREAK and state in ("FOCUS", "DISTRACTED"):
            state = "BREAK"          # on a break the phone is allowed
        self.video.show_frame(frame, state, v.mmss if v.phase != IDLE else "", v.phase,
                              self.focus_btn.isChecked(), v.progress)
        notice = f"{self.cam_notice}  ·  " if self.cam_notice else ""
        self.cam_info.setText(f"{notice}{fps:.0f} FPS  ·  {status.get('info', '')}")
        if status.get("alert") and not on_break:        # breaks are phone-friendly: no nagging
            self.notify(status["alert"])

    def autofocus(self) -> None:
        self.cam.request_autofocus()

    def lock_focus(self) -> None:
        self.cam.request_focus_lock()

    def on_camera_notice(self, msg: str, sticky: bool = False) -> None:
        """Focus messages: in the info line, and in the notification bar when no coach bar is showing."""
        self.cam_notice = msg
        if self.notif.key in ("", "camera"):
            self.notif.show_note("info", "Camera focus", msg, key="camera", timeout_s=None if sticky else 4)
        if not sticky:
            QTimer.singleShot(4000, lambda m=msg: self.cam_notice == m and setattr(self, "cam_notice", ""))

    def on_threshold(self, v: int) -> None:
        self.thr_lbl.setText(f"{v}%")
        self.backend.set_option("threshold", v / 100)

    def on_camera_error(self, msg: str) -> None:
        self.video.setPixmap(QPixmap())
        self.video.setText(f"{msg}\nTry another camera from the menu above, or run with --fake")
        self.cam_info.setText(msg)

    def on_camera_changed(self, index: int) -> None:
        self.video.setPixmap(QPixmap())
        self.video.setText(f"Opening camera {index}...")
        self.cam.switch_camera(index)

    def closeEvent(self, event) -> None:
        self.ui_timer.stop()
        self.cam.stop()
        self.backend.close()
        super().closeEvent(event)


def run_app(backend: Backend | None = None, camera_index: int = 0, fake: bool = False,
            flip180: bool = False, mirror: bool = True) -> int:
    QApplication.setHighDpiScaleFactorRoundingPolicy(Qt.HighDpiScaleFactorRoundingPolicy.PassThrough)
    app = QApplication.instance() or QApplication(sys.argv)
    app.setStyleSheet(QSS)
    win = MainWindow(backend or MockBackend(), camera_index, fake, flip180=flip180, mirror=mirror)
    win.show()
    return app.exec()


def make_backend(kind: str, fake: bool, slm: str, ollama: str) -> Backend:
    if kind == "mock":
        return MockBackend()
    if kind == "auto" and fake:
        return FakeVisionBackend()
    if kind in ("auto", "focoos"):
        import importlib.util
        if importlib.util.find_spec("focoos") is not None:
            from focoos_backend import FocoosBackend
            return FocoosBackend(slm_model=slm, ollama_url=ollama)
        if kind == "focoos":
            raise SystemExit("Focoos is not installed. See README.md, 'Installation'.")
        print("[app] focoos not installed, using the placeholder backend")
    return FakeVisionBackend() if fake else MockBackend()


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--camera", type=int, default=0)
    ap.add_argument("--fake", action="store_true", help="animated test image instead of a camera")
    ap.add_argument("--flip", action="store_true", help="camera mounted upside down: rotate 180 degrees")
    ap.add_argument("--no-mirror", action="store_true", help="do not mirror the image left-right")
    ap.add_argument("--backend", choices=["auto", "focoos", "mock"], default="auto")
    ap.add_argument("--slm", default="gemma4:e2b", help="Ollama model name for the coach")
    ap.add_argument("--ollama", default="http://localhost:11434")
    args = ap.parse_args()
    sys.exit(run_app(make_backend(args.backend, args.fake, args.slm, args.ollama), args.camera, args.fake,
                     flip180=args.flip, mirror=not args.no_mirror))
