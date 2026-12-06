"""Session coach logic: posture calibration, slouch, phone and away time, one-shot alerts.

Pure Python (no Focoos, no Qt), so it is easy to test with a fake clock.
Merged from the standalone focus_coach.py prototype:
  - first CALIB_S seconds with a visible person = upright baseline (median head ratio)
  - slouch when the head ratio drops below SLOUCH_RATIO x baseline
  - seconds of phone-in-hand, slouching and away are accumulated for the SLM report
Alerts follow the CLAUDE.md contract: each one is returned ONCE, only after the behaviour
has lasted long enough (no false alarms), and never more often than the cooldown.
Phone warnings live in phone_monitor.py (Gemma photo check + repeat every 5 s); here we only count phone seconds.
"""
from __future__ import annotations

import statistics
import time

FOCUS, DISTRACTED, SLOUCH, AWAY = "FOCUS", "DISTRACTED", "SLOUCH", "AWAY"


class Session:
    CALIB_S = 5.0            # seconds of visible, upright posture used as the baseline
    SLOUCH_RATIO = 0.75      # slouch = head ratio below 75% of the baseline
    SLOUCH_ALERT_S = 5.0     # slouching this long -> chat nudge + posture bar
    WARN_EVERY_S = 5.0       # then a repeat warning (bar flash + beep) every 5 s while still slouching
    GRACE_S = 1.5            # a short "good posture" blip does not reset the slouch timer
    COOLDOWN_S = 60.0        # min seconds between two chat nudges (the bar and repeats are not limited)
    MAX_DT = 1.0             # ignore gaps (camera stall) longer than this

    def __init__(self, clock=time.monotonic):
        self.clock = clock
        self.reset()

    # ------------------------------------------------------------------ control
    def reset(self) -> None:
        """Demo reset: clear counters and calibrate again."""
        self.seconds = self.phone_s = self.slouch_s = self.away_s = 0.0
        self.slouch_alerts = 0
        self._last = None
        self._last_alert = -1e9
        self.recalibrate()

    def recalibrate(self) -> None:
        self._calib: list[float] = []
        self._calib_s = 0.0
        self.baseline: float | None = None
        self._slouch_run = 0.0
        self._slouch_sent = False
        self._slouch_last: float | None = None
        self._slouch_next_warn = 0.0
        self._pct = 100.0
        self.warning: str | None = None      # set by update(): repeat warning for this frame, else None

    @property
    def calibrating(self) -> bool:
        return self.baseline is None

    # ------------------------------------------------------------------ per frame
    def update(self, present: bool, phone: bool, ratio: float | None) -> tuple[str, str | None, str]:
        """Feed one frame. Returns (state, alert or None, posture text for the info line)."""
        now = self.clock()
        dt = 0.0 if self._last is None else min(self.MAX_DT, max(0.0, now - self._last))
        self._last = now
        self.seconds += dt
        self.warning = None

        if not present:
            self.away_s += dt
            self._slouch_run, self._slouch_sent, self._slouch_last = 0.0, False, None
            return AWAY, None, "no one at the desk"

        # posture: calibrate first, then compare with the baseline
        slouching, posture = False, "posture: no shoulders/ears visible"
        if ratio is not None:
            if self.baseline is None:
                self._calib.append(ratio)
                self._calib_s += dt
                left = max(0.0, self.CALIB_S - self._calib_s)
                posture = f"calibrating posture, sit upright... {left:.0f}s"
                if self._calib_s >= self.CALIB_S:
                    self.baseline = statistics.median(self._calib)
                    posture = "posture calibrated"
            else:
                slouching = ratio < self.SLOUCH_RATIO * self.baseline
                pct = 100 * ratio / self.baseline if self.baseline else 100
                self._pct = pct
                posture = f"posture {'SLOUCH' if slouching else 'ok'} ({pct:.0f}% of upright)"

        # sustained timers
        if phone:
            self.phone_s += dt
        if slouching:
            self.slouch_s += dt
            self._slouch_run += dt
            self._slouch_last = now
        elif self._slouch_run and (self._slouch_last is None or now - self._slouch_last > self.GRACE_S):
            self._slouch_run, self._slouch_sent, self._slouch_last = 0.0, False, None   # really sat up

        in_slouch = self._slouch_run > 0
        state = DISTRACTED if phone else SLOUCH if in_slouch else FOCUS
        return state, self._slouch_events(now, slouching), posture

    def _slouch_events(self, now: float, slouching: bool) -> str | None:
        """First time over SLOUCH_ALERT_S: chat nudge (respecting the cooldown).
        Afterwards: self.warning every WARN_EVERY_S while still slouching."""
        if self._slouch_run < self.SLOUCH_ALERT_S:
            return None
        if not self._slouch_sent:
            self._slouch_sent = True
            self._slouch_next_warn = now + self.WARN_EVERY_S
            if now - self._last_alert >= self.COOLDOWN_S:
                self._last_alert = now
                self.slouch_alerts += 1
                return (f"You've been slouching for {self._slouch_run:.0f} s: your head is much lower than "
                        f"in your upright calibration ({self._pct:.0f}%). Sit back and lift your screen a bit. "
                        f"I'll remind you every {self.WARN_EVERY_S:.0f} s until you sit up.")
            return None
        if slouching and now >= self._slouch_next_warn:
            self._slouch_next_warn = now + self.WARN_EVERY_S
            self.warning = (f"Still slouching: {self._slouch_run:.0f} s. "
                            f"Sit back, shoulders down, chin up.")
        return None

    def posture_status(self) -> dict:
        """Live posture for the UI bar and the SLM."""
        if self.calibrating:
            st = "calibrating"
        else:
            st = "slouch" if self._slouch_run > 0 else "ok"
        return {"state": st, "slouch_run_s": round(self._slouch_run), "warned": self._slouch_sent,
                "pct_of_upright": round(self._pct)}

    # ------------------------------------------------------------------ report
    def stats(self) -> dict:
        """Rounded numbers for the SLM context and the status reply."""
        return {"session_s": round(self.seconds), "phone_s": round(self.phone_s),
                "slouch_s": round(self.slouch_s), "away_s": round(self.away_s),
                "slouch_alerts": self.slouch_alerts,
                "posture_calibrated": not self.calibrating}
