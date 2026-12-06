"""Auto-pause when nobody is at the desk, auto-resume 5 s after someone comes back.

Pure logic with an injectable clock (easy to test); app.py applies the returned events to the Pomodoro.

  PRESENT --no one in frame--> LEAVING --LEAVE_S, focus timer running--> AWAY  (event "pause")
  AWAY --someone back--> RETURNING (event "returning")
  RETURNING --gone again--> AWAY (event "cancel")
  RETURNING --RETURN_S--> PRESENT (event "resume")

LEAVE_S filters out detection flicker (one missed frame must not stop the timer).
Only a running FOCUS timer is paused; a break keeps running (leaving the desk is the point of a break).
"""
from __future__ import annotations

import time
from typing import Optional

PRESENT, LEAVING, AWAY, RETURNING = "present", "leaving", "away", "returning"


class PresenceGuard:
    LEAVE_S = 3.0     # nobody visible this long -> pause the focus timer
    RETURN_S = 5.0    # visible again this long -> resume

    def __init__(self, clock=time.monotonic):
        self.clock = clock
        self.reset()

    def reset(self) -> None:
        """Back to normal (demo reset, or the user pressed Start/Pause themselves)."""
        self.state = PRESENT
        self.away_since: Optional[float] = None
        self.back_since: Optional[float] = None

    @property
    def auto_paused(self) -> bool:
        return self.state in (AWAY, RETURNING)

    def update(self, present: bool, can_pause: bool) -> Optional[str]:
        """Feed one frame. can_pause = a FOCUS timer is running right now.
        Returns "pause", "returning", "cancel", "resume" or None."""
        now = self.clock()
        if self.state == PRESENT:
            if not present:
                self.state, self.away_since = LEAVING, now
            return None
        if self.state == LEAVING:
            if present:
                self.state, self.away_since = PRESENT, None
            elif can_pause and now - self.away_since >= self.LEAVE_S:
                self.state = AWAY
                return "pause"
            return None
        if self.state == AWAY:
            if present:
                self.state, self.back_since = RETURNING, now
                return "returning"
            return None
        # RETURNING
        if not present:
            self.state, self.back_since = AWAY, None
            return "cancel"
        if now - self.back_since >= self.RETURN_S:
            self.state = PRESENT
            return "resume"
        return None

    def countdown(self) -> int:
        """Whole seconds left before the timer resumes (RETURNING only)."""
        if self.state != RETURNING or self.back_since is None:
            return 0
        return max(0, int(self.RETURN_S - (self.clock() - self.back_since) + 0.999))

    def away_s(self) -> float:
        """How long the person was away: first empty frame -> first frame back (or now, if still away)."""
        if self.away_since is None:
            return 0.0
        end = self.back_since if self.back_since is not None else self.clock()
        return max(0.0, end - self.away_since)
