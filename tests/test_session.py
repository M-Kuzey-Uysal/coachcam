import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from session import AWAY, DISTRACTED, FOCUS, SLOUCH, Session  # noqa: E402
from vision import head_ratio  # noqa: E402


class Clock:
    def __init__(self):
        self.t = 0.0

    def __call__(self):
        return self.t


WARNINGS = []


def run(s, c, seconds, **frame):
    """Feed one frame every 0.1 s; return the alerts that fired (repeat warnings go to WARNINGS)."""
    alerts = []
    for _ in range(int(round(seconds * 10))):
        c.t += 0.1
        _, alert, _ = s.update(**frame)
        if alert:
            alerts.append(alert)
        if s.warning:
            WARNINGS.append(s.warning)
    return alerts


def test_head_ratio():
    k = np.zeros((17, 3), np.float32)
    k[3] = (280, 100, 0.9)
    k[4] = (320, 100, 0.9)
    k[5] = (250, 160, 0.9)
    k[6] = (350, 160, 0.9)
    assert abs(head_ratio(k) - 0.6) < 1e-6           # (160 - 100) / 100
    k[4, 2] = 0.0                                     # one ear hidden: still measurable
    assert abs(head_ratio(k) - 0.6) < 1e-6
    k[6, 2] = 0.0                                     # a shoulder hidden: not measurable
    assert head_ratio(k) is None


def test_calibration_then_slouch_alert_once():
    c = Clock()
    s = Session(clock=c)
    s.update(present=True, phone=False, ratio=0.6)
    assert s.calibrating
    run(s, c, 5.1, present=True, phone=False, ratio=0.6)
    assert not s.calibrating and abs(s.baseline - 0.6) < 1e-9
    state, _, posture = s.update(present=True, phone=False, ratio=0.58)
    assert state == FOCUS and "ok" in posture
    alerts = run(s, c, 25, present=True, phone=False, ratio=0.3)   # head dropped to half (alert after SLOUCH_ALERT_S)
    assert len(alerts) == 1 and "slouching" in alerts[0]
    assert s.update(present=True, phone=False, ratio=0.3)[0] == SLOUCH
    assert 24 <= s.stats()["slouch_s"] <= 26


def test_phone_time_is_counted():
    c = Clock()
    s = Session(clock=c)
    alerts = run(s, c, 12, present=True, phone=True, ratio=0.6)    # warnings live in PhoneMonitor now
    assert alerts == [] and s.update(present=True, phone=True, ratio=0.6)[0] == DISTRACTED
    assert 11 <= s.stats()["phone_s"] <= 13


def test_away_and_reset():
    c = Clock()
    s = Session(clock=c)
    alerts = run(s, c, 3, present=False, phone=False, ratio=None)
    assert alerts == [] and s.update(present=False, phone=False, ratio=None)[0] == AWAY
    assert s.stats()["away_s"] == 3
    s.reset()
    assert s.stats()["away_s"] == 0 and s.calibrating


def test_slouch_repeats_every_5s_and_grace():
    c = Clock()
    s = Session(clock=c)
    run(s, c, 5.2, present=True, phone=False, ratio=0.6)            # calibrated
    WARNINGS.clear()
    alerts = run(s, c, Session.SLOUCH_ALERT_S + 0.2, present=True, phone=False, ratio=0.3)
    assert len(alerts) == 1 and WARNINGS == []
    assert s.posture_status()["warned"] and s.posture_status()["state"] == "slouch"
    run(s, c, 2 * Session.WARN_EVERY_S + 1, present=True, phone=False, ratio=0.3)
    assert len(WARNINGS) == 2 and "Still slouching" in WARNINGS[0]
    run(s, c, 1.0, present=True, phone=False, ratio=0.6)            # 1 s blip of good posture: ignored
    assert s.posture_status()["state"] == "slouch"
    run(s, c, 2.0, present=True, phone=False, ratio=0.6)            # really sat up
    assert s.posture_status() ["state"] == "ok" and not s.posture_status()["warned"]
