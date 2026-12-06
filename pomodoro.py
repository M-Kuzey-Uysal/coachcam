"""Pomodoro timer logic, independent of the UI (easy to test)."""
from __future__ import annotations

import time
from dataclasses import dataclass

IDLE, FOCUS, BREAK = "idle", "focus", "break"


@dataclass
class TimerView:
    phase: str
    remaining_s: float
    total_s: float
    running: bool
    cycle: int

    @property
    def progress(self) -> float:
        return 0.0 if self.total_s <= 0 else 1.0 - self.remaining_s / self.total_s

    @property
    def mmss(self) -> str:
        s = int(round(max(0.0, self.remaining_s)))
        return f"{s // 60:02d}:{s % 60:02d}"


class Pomodoro:
    """Monotonic-clock timer: accurate even if the UI stalls."""

    def __init__(self, focus_min: float = 25, break_min: float = 5, clock=time.monotonic, wall=time.time):
        self.clock = clock
        self.wall = wall
        self.history: list[dict] = []      # chronology: one entry per running stretch of focus or break
        self._seg: dict | None = None
        self.focus_s = focus_min * 60
        self.break_s = break_min * 60
        self.phase = IDLE
        self.cycle = 0
        self.running = False
        self._remaining = self.focus_s
        self._t_ref = 0.0
        self.focus_done_s = 0.0     # completed focus time today
        self.breaks_done = 0

    # -- control
    def configure(self, focus_min: float, break_min: float) -> None:
        self.focus_s, self.break_s = focus_min * 60, break_min * 60
        self.reset()

    def set_remaining(self, seconds: float) -> None:
        """Manually set the time left in the current phase (handy for demos)."""
        seconds = max(1.0, float(seconds))
        if self.phase == IDLE:
            self.phase, self.cycle = FOCUS, max(1, self.cycle or 1)
        if self.phase == FOCUS and seconds > self.focus_s:
            self.focus_s = seconds
        if self.phase == BREAK and seconds > self.total():
            self._break_total = seconds
        self._remaining = seconds
        self._t_ref = self.clock()

    def start(self) -> None:
        if self.phase == IDLE:
            self.phase, self.cycle, self._remaining = FOCUS, max(1, self.cycle or 1), self.focus_s
        if not self.running:
            self.running = True
            self._t_ref = self.clock()
            self._open_seg()

    def pause(self, note: str = "paused", rewind_s: float = 0.0) -> None:
        """rewind_s gives back time that already ran before the pause was decided
        (auto-pause waits a few seconds to be sure nobody is at the desk)."""
        if self.running:
            self._remaining = min(self.total(), self.remaining() + max(0.0, rewind_s))
            self.running = False
            self._close_seg(note, ago_s=max(0.0, rewind_s))

    def toggle(self) -> None:
        self.pause() if self.running else self.start()

    def reset(self) -> None:
        self._close_seg("reset")
        self.phase, self.running, self.cycle = IDLE, False, 0
        self._remaining = self.focus_s

    def start_break(self, minutes: float | None = None) -> None:
        self._account_partial_focus()
        self._close_seg("manual break")
        self.phase = BREAK
        self._remaining = (minutes * 60) if minutes else self.break_s
        self._break_total = self._remaining
        self.running = True
        self._t_ref = self.clock()
        self._open_seg()

    def skip(self) -> str:
        return self._advance(completed=False)

    # -- time
    def remaining(self) -> float:
        if not self.running:
            return self._remaining
        return max(0.0, self._remaining - (self.clock() - self._t_ref))

    def total(self) -> float:
        if self.phase == BREAK:
            return getattr(self, "_break_total", self.break_s)
        return self.focus_s

    def tick(self) -> str | None:
        """Call often. Returns the new phase when a phase just finished, else None."""
        if self.running and self.remaining() <= 0:
            return self._advance(completed=True)
        return None

    def view(self) -> TimerView:
        return TimerView(self.phase, self.remaining(), self.total(), self.running, self.cycle)

    # -- internals
    def _account_partial_focus(self) -> None:
        if self.phase == FOCUS:
            self.focus_done_s += self.focus_s - self.remaining()

    def _open_seg(self) -> None:
        if self._seg is None and self.phase in (FOCUS, BREAK):
            self._seg = {"phase": self.phase, "start": self.wall(), "end": None, "note": "", "cycle": self.cycle}
            self.history.append(self._seg)

    def _close_seg(self, note: str, ago_s: float = 0.0) -> None:
        if self._seg is not None:
            self._seg["end"] = max(self._seg["start"], self.wall() - ago_s)
            self._seg["note"] = note
            self._seg = None

    def _advance(self, completed: bool) -> str:
        self._close_seg("completed" if completed else "skipped")
        if self.phase in (FOCUS, IDLE):
            if completed:
                self.focus_done_s += self.focus_s
            else:
                self._account_partial_focus()
            self.phase, self._remaining = BREAK, self.break_s
            self._break_total = self.break_s
        else:
            self.breaks_done += 1
            self.cycle += 1
            self.phase, self._remaining = FOCUS, self.focus_s
        self._t_ref = self.clock()
        self.running = True
        self._open_seg()
        return self.phase
