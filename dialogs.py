"""Work chronology window (History) and the parser for typing on the clock."""
from __future__ import annotations

import re
import time

from PySide6.QtCore import QRectF, Qt
from PySide6.QtGui import QColor, QFont, QPainter, QPen
from PySide6.QtWidgets import (QDialog, QDialogButtonBox, QHeaderView, QLabel, QTableWidget, QTableWidgetItem,
                               QVBoxLayout, QWidget)

FOCUS_C, BREAK_C, GRID_C, INK_C, MUTED_C = "#2F6FDE", "#2E9E5B", "#E2E5EB", "#1B2433", "#5B6576"


def set_theme(dark: bool) -> None:
    """Colours the History timeline draws with (the rest follows the app stylesheet)."""
    global GRID_C, INK_C, MUTED_C
    GRID_C, INK_C, MUTED_C = ("#2A3442", "#E6EAF0", "#8D97A8") if dark else ("#E2E5EB", "#1B2433", "#5B6576")


def fmt_dur(s: float) -> str:
    s = int(round(max(0, s)))
    return f"{s // 3600}h {(s % 3600) // 60:02d}m" if s >= 3600 else f"{s // 60}m {s % 60:02d}s"


class Timeline(QWidget):
    """Horizontal bar: focus blocks in blue, breaks in green, on a real clock axis."""

    def __init__(self, history: list[dict]):
        super().__init__()
        self.history = history
        self.setMinimumHeight(120)

    def paintEvent(self, _):
        p = QPainter(self)
        p.setRenderHint(QPainter.Antialiasing)
        w = self.width()
        left, right, top, bar_h = 16, 16, 34, 40
        now = time.time()
        segs = [(s["phase"], s["start"], s["end"] or now) for s in self.history]
        if not segs:
            p.setPen(QColor(MUTED_C))
            p.drawText(self.rect(), Qt.AlignCenter, "No sessions yet. Start the timer to build your timeline.")
            return
        t0, t1 = segs[0][1], max(now, segs[-1][2])
        t1 = max(t1, t0 + 10 * 60)                    # at least a 10-minute axis
        span = t1 - t0
        X = lambda t: left + (t - t0) / span * (w - left - right)
        # axis with ticks every 5/10/15/30/60 minutes
        step = next(m for m in (1, 5, 10, 15, 30, 60, 120) if span / (m * 60) <= 8) * 60
        p.setFont(QFont("Segoe UI", 9))
        first = (int(t0 // step) + 1) * step
        p.setPen(QPen(QColor(GRID_C), 1))
        p.drawRoundedRect(QRectF(left, top, w - left - right, bar_h), 6, 6)
        t = first
        while t < t1:
            x = X(t)
            p.setPen(QPen(QColor(GRID_C), 1))
            p.drawLine(int(x), top - 4, int(x), top + bar_h + 4)
            p.setPen(QColor(MUTED_C))
            p.drawText(int(x) - 20, top + bar_h + 22, 40, 14, Qt.AlignCenter, time.strftime("%H:%M", time.localtime(t)))
            t += step
        for phase, a, b in segs:
            col = QColor(FOCUS_C if phase == "focus" else BREAK_C)
            p.setPen(Qt.NoPen)
            p.setBrush(col)
            p.drawRoundedRect(QRectF(X(a), top + 2, max(3.0, X(b) - X(a)), bar_h - 4), 4, 4)
        # now marker
        p.setPen(QPen(QColor(INK_C), 2, Qt.DashLine))
        p.drawLine(int(X(now)), top - 8, int(X(now)), top + bar_h + 8)
        # legend
        p.setFont(QFont("Segoe UI", 9, QFont.Bold))
        for i, (name, c) in enumerate((("Focus", FOCUS_C), ("Break", BREAK_C))):
            x = left + i * 90
            p.setPen(Qt.NoPen)
            p.setBrush(QColor(c))
            p.drawRoundedRect(QRectF(x, 8, 14, 14), 3, 3)
            p.setPen(QColor(INK_C))
            p.drawText(x + 20, 20, name)


class HistoryDialog(QDialog):
    def __init__(self, timer, parent=None):
        super().__init__(parent)
        self.setWindowTitle("Work chronology · CoachCAM")
        self.resize(720, 480)
        hist = timer.history
        now = time.time()
        focus = sum((s["end"] or now) - s["start"] for s in hist if s["phase"] == "focus")
        brk = sum((s["end"] or now) - s["start"] for s in hist if s["phase"] == "break")
        lay = QVBoxLayout(self)
        title = QLabel("Today's sessions")
        title.setStyleSheet("font-size:18px; font-weight:700;")
        lay.addWidget(title)
        summary = QLabel(f"Focus {fmt_dur(focus)}   ·   Breaks {fmt_dur(brk)}   ·   "
                         f"{sum(1 for s in hist if s['phase'] == 'focus' and s['note'] == 'completed')} full focus blocks")
        summary.setStyleSheet(f"color:{MUTED_C};")
        lay.addWidget(summary)
        self.timeline = Timeline(hist)
        lay.addWidget(self.timeline)
        table = QTableWidget(len(hist), 5)
        table.setHorizontalHeaderLabels(["Type", "Start", "End", "Duration", "Ended by"])
        table.verticalHeader().setVisible(False)
        table.setEditTriggers(QTableWidget.NoEditTriggers)
        table.horizontalHeader().setSectionResizeMode(QHeaderView.Stretch)
        for r, s in enumerate(reversed(hist)):                         # newest first
            end = s["end"]
            cells = ["Focus" if s["phase"] == "focus" else "Break",
                     time.strftime("%H:%M:%S", time.localtime(s["start"])),
                     time.strftime("%H:%M:%S", time.localtime(end)) if end else "running",
                     fmt_dur((end or now) - s["start"]), s["note"] or "running"]
            for c, text in enumerate(cells):
                item = QTableWidgetItem(text)
                if c == 0:
                    item.setForeground(QColor(FOCUS_C if s["phase"] == "focus" else BREAK_C))
                table.setItem(r, c, item)
        lay.addWidget(table, 1)
        btns = QDialogButtonBox(QDialogButtonBox.Close)
        btns.rejected.connect(self.reject)
        lay.addWidget(btns)


def parse_mmss(text: str) -> float | None:
    text = text.strip()
    if not text:
        return None
    m = re.fullmatch(r"(\d{1,3})(?::(\d{1,2}))?", text)
    if not m:
        return None
    mins, secs = int(m.group(1)), int(m.group(2) or 0)
    return mins * 60 + secs if (mins or secs) and secs < 60 else None


def parse_clock_input(text: str) -> dict | None:
    """What the user typed on the clock.
    "50/10" or "50-10" -> new focus and break lengths (minutes)
    "45" or "12:30" or "0:10" -> a duration in seconds
    """
    t = text.strip().replace(" ", "")
    m = re.fullmatch(r"(\d{1,3})[/\-](\d{1,2})", t)
    if m:
        f, b = int(m.group(1)), int(m.group(2))
        if 1 <= f <= 180 and 1 <= b <= 60:
            return {"focus_min": f, "break_min": b}
        return None
    secs = parse_mmss(t)
    if secs is None or secs > 180 * 60:
        return None
    return {"seconds": secs}
