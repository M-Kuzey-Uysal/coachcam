import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from backend import MockBackend, parse_command  # noqa: E402
from pomodoro import BREAK, FOCUS, IDLE, Pomodoro  # noqa: E402


class Clock:
    def __init__(self):
        self.t = 0.0

    def __call__(self):
        return self.t


def test_pomodoro_cycle():
    c = Clock()
    p = Pomodoro(25, 10, clock=c)
    assert p.phase == IDLE and p.view().mmss == "25:00"
    p.start()
    c.t = 60
    assert p.view().mmss == "24:00"
    p.pause()
    c.t = 600
    assert p.view().mmss == "24:00"          # paused time does not count
    p.start()
    c.t = 600 + 24 * 60
    assert p.tick() == BREAK
    assert p.focus_done_s == 25 * 60
    assert p.view().mmss == "10:00"
    c.t += 10 * 60
    assert p.tick() == FOCUS
    assert p.breaks_done == 1 and p.cycle == 2


def test_manual_break_counts_partial_focus():
    c = Clock()
    p = Pomodoro(25, 5, clock=c)
    p.start()
    c.t = 600
    p.start_break(3)
    assert p.phase == BREAK and p.view().mmss == "03:00"
    assert p.focus_done_s == 600


def test_commands():
    a = parse_command("Pomodoro 25-10 ile çalışacağım")["actions"][0]
    assert a == {"type": "set_pomodoro", "focus_min": 25, "break_min": 10, "start": True}
    assert parse_command("50/10")["actions"][0]["focus_min"] == 50
    assert parse_command("pomodoro")["actions"][0]["focus_min"] == 25
    assert parse_command("take a 5 min break")["actions"][0] == {"type": "break", "minutes": 5}
    assert parse_command("mola ver")["actions"][0]["type"] == "break"
    assert parse_command("durdur")["actions"][0]["type"] == "pause"
    assert parse_command("devam")["actions"][0]["type"] == "start"
    assert parse_command("remind me to drink water every 40 minutes")["actions"][0]["every_min"] == 40
    assert parse_command("blabla")["actions"] == []
    assert parse_command("Session report")["reply"] == "__STATUS__"
    assert parse_command("recalibrate my posture")["actions"] == [{"type": "recalibrate"}]


def test_mock_status_reply():
    out = MockBackend(think_s=0).chat("status", {"stats": {"focus_min": 12, "breaks": 1},
                                                 "timer": {"phase": "focus", "remaining": "13:00"}})
    assert "12 min" in out["reply"]


def test_history_and_manual_time():
    c, wall = Clock(), Clock()
    p = Pomodoro(25, 5, clock=c, wall=wall)
    p.start()
    c.t = wall.t = 300
    p.pause()
    c.t = wall.t = 400
    p.start()
    p.set_remaining(10)                      # demo: jump to the end of the block
    c.t = wall.t = 411
    assert p.tick() == BREAK
    phases = [(h["phase"], h["note"]) for h in p.history]
    assert phases == [("focus", "paused"), ("focus", "completed"), ("break", "")]
    assert p.history[0]["start"] == 0 and p.history[0]["end"] == 300
    assert p.history[-1]["end"] is None       # the running block stays open
    p.reset()
    assert p.history[-1]["note"] == "reset"


def test_clock_input():
    from dialogs import parse_clock_input
    assert parse_clock_input("50/10") == {"focus_min": 50, "break_min": 10}
    assert parse_clock_input("25-5") == {"focus_min": 25, "break_min": 5}
    assert parse_clock_input("45") == {"seconds": 2700}
    assert parse_clock_input("12:30") == {"seconds": 750}
    assert parse_clock_input(" 0:10 ") == {"seconds": 10}
    for bad in ("", "abc", "1:75", "0", "300/5", "999"):
        assert parse_clock_input(bad) is None
