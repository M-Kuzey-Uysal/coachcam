"""Phone-use monitor: camera heuristic -> Gemma photo check -> repeated warnings.

Flow (all times in seconds, see the constants):
  1. in_hand comes from vision.phone_in_hand() every frame. Short gaps (< GRACE_S) are ignored,
     because the phone box flickers and the detector only runs every N frames.
  2. After VERIFY_AFTER_S of continuous holding, a cropped photo is sent to the verifier
     (gemma4:e2b with an image) in a background thread, so the camera never freezes.
  3. Verifier says "using"  -> one chat alert with Gemma's reason, then a warning every WARN_EVERY_S.
     Verifier says "not using" -> stay quiet, ask again after RECHECK_S if still holding.
     No answer within VERIFY_TIMEOUT_S, or an error -> trust the camera heuristic and warn.
  4. Phone out of hand for GRACE_S -> everything resets.

Pure logic: the verifier is injected and the clock is injectable, so it is easy to test.
"""
from __future__ import annotations

import threading
import time
from typing import Callable, Optional

IDLE, TRACKING, VERIFYING, CONFIRMED, REJECTED = "idle", "tracking", "verifying", "confirmed", "rejected"

Verifier = Callable[[bytes], "tuple[bool, str]"]


class PhoneMonitor:
    VERIFY_AFTER_S = 5.0      # continuous "in hand" before asking Gemma
    WARN_EVERY_S = 5.0        # repeat warning period once use is confirmed
    GRACE_S = 1.5             # ignore detection gaps shorter than this
    RECHECK_S = 15.0          # Gemma said "not using": ask again after this long
    VERIFY_TIMEOUT_S = 8.0    # Gemma too slow / down: fall back to the camera heuristic
    MIN_HOLD_S = 1.0          # in hand at least this long before the state becomes DISTRACTED

    def __init__(self, verifier: Optional[Verifier] = None, clock=time.monotonic, threaded: bool = True):
        self.verifier, self.clock, self.threaded = verifier, clock, threaded
        self._lock = threading.Lock()
        self.reset()

    # ------------------------------------------------------------------ control
    def reset(self) -> None:
        with self._lock:
            self._req_id = getattr(self, "_req_id", 0) + 1     # results of older requests are ignored
            self._result: Optional[tuple[int, bool, str, bool]] = None
        self.state = IDLE
        self.start = self.last_seen = 0.0
        self.verify_started = self.next_warn = self.recheck_at = 0.0
        self.reason = ""
        self.via_gemma = False
        self.rechecking = False   # this check follows a Gemma "not using": not a distraction until Gemma says so
        self.warnings_sent = 0

    # ------------------------------------------------------------------ per frame
    def update(self, in_hand: bool, get_photo: Callable[[], Optional[bytes]]) -> dict:
        """Feed one frame. get_photo() is only called when a check is needed.
        Returns events: {"alert": str} once on confirmation, {"warning": str} every WARN_EVERY_S."""
        now = self.clock()
        events: dict = {}

        if in_hand:
            if self.state == IDLE:
                self.state, self.start = TRACKING, now
            self.last_seen = now
        elif self.state != IDLE and now - self.last_seen > self.GRACE_S:
            self.reset()
            return events
        if self.state == IDLE:
            return events

        held = self.held_s(now)

        if self.state == TRACKING and held >= self.VERIFY_AFTER_S:
            self._request(get_photo, now)

        if self.state == REJECTED and now >= self.recheck_at:
            self._request(get_photo, now)

        if self.state == VERIFYING:
            res = self._take_result()
            if res is not None:
                using, reason, ok = res
                if using:
                    self._confirm(now, reason, via_gemma=ok, events=events, held=held)
                else:
                    self.state, self.reason, self.via_gemma = REJECTED, reason, ok
                    self.recheck_at = now + self.RECHECK_S
            elif now - self.verify_started > self.VERIFY_TIMEOUT_S:
                with self._lock:
                    self._req_id += 1                            # ignore the late answer
                self._confirm(now, "Gemma did not answer in time, going by the camera", via_gemma=False,
                              events=events, held=held)

        elif self.state == CONFIRMED and now >= self.next_warn:
            self.warnings_sent += 1
            self.next_warn = now + self.WARN_EVERY_S
            events["warning"] = f"Distracted: Phone in Hand · {held:.0f} s. Put it down and get back to work."

        return events

    # ------------------------------------------------------------------ helpers
    @property
    def distracted(self) -> bool:
        """DISTRACTED = phone really in hand: held >= MIN_HOLD_S, and Gemma did not say "not using".
        A re-check after a "not using" answer keeps that answer until Gemma changes its mind."""
        if self.state == VERIFYING:
            return not self.rechecking
        if self.state == CONFIRMED:
            return True
        return self.state == TRACKING and self.held_s() >= self.MIN_HOLD_S

    def held_s(self, now: Optional[float] = None) -> float:
        if self.state == IDLE:
            return 0.0
        return (self.clock() if now is None else now) - self.start

    def _confirm(self, now: float, reason: str, via_gemma: bool, events: dict, held: float) -> None:
        self.state, self.reason, self.via_gemma = CONFIRMED, reason, via_gemma
        self.next_warn = now + self.WARN_EVERY_S
        source = "Gemma checked the camera" if via_gemma else "camera heuristic"
        why = f": {reason}" if reason else ""
        events["alert"] = (f"Distracted: Phone in Hand ({source}){why}. It has been in your hand for {held:.0f} s. "
                           f"A phone lying on the desk is fine; I'll remind you every {self.WARN_EVERY_S:.0f} s "
                           f"until you put it down.")

    def _request(self, get_photo: Callable[[], Optional[bytes]], now: float) -> None:
        self.rechecking = self.state == REJECTED
        self.state, self.verify_started = VERIFYING, now
        with self._lock:
            self._req_id += 1
            req = self._req_id
            self._result = None
        photo = None
        try:
            photo = get_photo()
        except Exception:
            photo = None
        if self.verifier is None or photo is None:
            self._store(req, True, "no photo check available", False)
            return
        if self.threaded:
            threading.Thread(target=self._run_verifier, args=(req, photo), daemon=True,
                             name="phone-verify").start()
        else:
            self._run_verifier(req, photo)

    def _run_verifier(self, req: int, photo: bytes) -> None:
        try:
            using, reason = self.verifier(photo)
            self._store(req, bool(using), str(reason or "").strip(), True)
        except Exception as exc:                                  # Gemma down: trust the camera
            self._store(req, True, f"Gemma unavailable ({type(exc).__name__}), going by the camera", False)

    def _store(self, req: int, using: bool, reason: str, ok: bool) -> None:
        with self._lock:
            if req == self._req_id:
                self._result = (req, using, reason, ok)

    def _take_result(self) -> Optional[tuple[bool, str, bool]]:
        with self._lock:
            res, self._result = self._result, None
        return None if res is None else res[1:]

    # ------------------------------------------------------------------ text for the UI / SLM
    def describe(self) -> str:
        held = self.held_s()
        if self.state == IDLE:
            return "phone: not in hand"
        if self.state == TRACKING and held < self.MIN_HOLD_S:
            return "phone touched"
        if self.state == TRACKING:
            return f"phone in hand {held:.0f}s (check at {self.VERIFY_AFTER_S:.0f}s)"
        if self.state == VERIFYING and self.rechecking:
            return f"phone in hand {held:.0f}s · Gemma: not using ({self.reason}) · checking again..."
        if self.state == VERIFYING:
            return f"phone in hand {held:.0f}s · checking photo with Gemma..."
        if self.state == CONFIRMED:
            who = "Gemma" if self.via_gemma else "camera"
            return f"phone IN USE {held:.0f}s ({who}: {self.reason})"
        return f"phone in hand {held:.0f}s · Gemma: not using ({self.reason})"

    def stats(self) -> dict:
        held = self.held_s()
        check_in = max(0, int(self.VERIFY_AFTER_S - held + 0.999)) if self.state == TRACKING else 0
        return {"state": self.state, "in_hand_s": round(held), "reason": self.reason,
                "verified_by_gemma": self.via_gemma, "warnings_sent": self.warnings_sent,
                "distracted": self.distracted, "check_in_s": check_in, "rechecking": self.rechecking}
