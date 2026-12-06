import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from pomodoro import Pomodoro  # noqa: E402
from presence import AWAY, LEAVING, PRESENT, RETURNING, PresenceGuard  # noqa: E402


class Clock:
    def __init__(self):
        self.t = 0.0

    def __call__(self):
        return self.t


def feed(g, c, seconds, present, can_pause=True, step=0.1):
    events = []
    for _ in range(int(round(seconds / step))):
        c.t += step
        ev = g.update(present, can_pause)
        if ev:
            events.append(ev)
    return events


def test_flicker_does_not_pause():
    c = Clock()
    g = PresenceGuard(clock=c)
    assert feed(g, c, 2.5, present=False) == [] and g.state == LEAVING
    assert feed(g, c, 0.1, present=True) == [] and g.state == PRESENT


def test_pause_then_resume_after_5s():
    c = Clock()
    g = PresenceGuard(clock=c)
    assert feed(g, c, 3.1, present=False) == ["pause"] and g.state == AWAY and g.auto_paused
    feed(g, c, 60, present=False)
    assert feed(g, c, 1, present=True) == ["returning"] and g.state == RETURNING
    assert g.countdown() == 5                          # 0.9 s back -> "resuming in 5 s" (rounded up)
    assert feed(g, c, 4.2, present=True) == ["resume"] and g.state == PRESENT
    assert 63 < g.away_s() < 64.5                      # left at ~0.1 s, back at ~63.2 s


def test_leaving_again_during_countdown_cancels():
    c = Clock()
    g = PresenceGuard(clock=c)
    feed(g, c, 3.1, present=False)
    assert feed(g, c, 2, present=True) == ["returning"]
    assert feed(g, c, 0.5, present=False) == ["cancel"] and g.state == AWAY
    assert feed(g, c, 5.3, present=True) == ["returning", "resume"]


def test_no_pause_when_timer_not_running_in_focus():
    c = Clock()
    g = PresenceGuard(clock=c)
    assert feed(g, c, 10, present=False, can_pause=False) == []      # idle timer or a break: keep going
    assert not g.auto_paused


def test_pomodoro_pause_rewinds_the_detection_delay():
    c, wall = Clock(), Clock()
    p = Pomodoro(25, 5, clock=c, wall=wall)
    p.start()
    c.t = wall.t = 63                                  # left at 60 s, auto-pause decided at 63 s
    p.pause(note="away", rewind_s=3)
    assert p.view().mmss == "24:00"                    # timer continues from where the person left
    assert p.history[-1]["note"] == "away" and p.history[-1]["end"] == 60
