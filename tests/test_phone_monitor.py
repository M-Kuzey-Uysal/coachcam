import json
import sys
import threading
import time
from http.server import BaseHTTPRequestHandler, HTTPServer
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import focoos_backend as fb  # noqa: E402
from phone_monitor import CONFIRMED, IDLE, REJECTED, TRACKING, VERIFYING, PhoneMonitor  # noqa: E402


class Clock:
    def __init__(self):
        self.t = 0.0

    def __call__(self):
        return self.t


def feed(m, c, seconds, in_hand=True, step=0.1):
    """One frame every `step` s; returns (alerts, warnings) fired."""
    alerts, warns = [], []
    for _ in range(int(round(seconds / step))):
        c.t += step
        ev = m.update(in_hand, lambda: b"jpeg")
        alerts += [ev["alert"]] if "alert" in ev else []
        warns += [ev["warning"]] if "warning" in ev else []
    return alerts, warns


def test_confirmed_use_alert_once_then_warn_every_5s():
    c, photos = Clock(), []
    m = PhoneMonitor(verifier=lambda jpg: (photos.append(jpg) or True, "looking at the screen"),
                     clock=c, threaded=False)
    a, w = feed(m, c, PhoneMonitor.VERIFY_AFTER_S - 0.1)
    assert a == [] and w == [] and m.state == TRACKING and photos == []      # nothing before 10 s
    a, w = feed(m, c, 0.3)                                                    # timer started at frame 1
    assert len(photos) == 1 and m.state == CONFIRMED
    assert len(a) == 1 and "Gemma checked the camera" in a[0] and "looking at the screen" in a[0]
    assert a[0].startswith("Distracted: Phone in Hand") and m.distracted
    a, w = feed(m, c, 3 * PhoneMonitor.WARN_EVERY_S + 1)                      # -> 3 repeat warnings
    assert a == [] and len(w) == 3 and "Distracted: Phone in Hand" in w[0]
    assert len(photos) == 1                                                   # Gemma asked only once


def test_detection_gaps_are_tolerated_but_putting_it_down_resets():
    c = Clock()
    m = PhoneMonitor(verifier=lambda jpg: (True, "x"), clock=c, threaded=False)
    feed(m, c, PhoneMonitor.VERIFY_AFTER_S - 2)
    feed(m, c, 1.0, in_hand=False)                 # 1 s flicker < 1.5 s grace
    assert m.state == TRACKING and PhoneMonitor.VERIFY_AFTER_S - 1.2 < m.held_s() < PhoneMonitor.VERIFY_AFTER_S - 0.9
    feed(m, c, 2.0, in_hand=False)                 # really put down
    assert m.state == IDLE
    a, _ = feed(m, c, PhoneMonitor.VERIFY_AFTER_S - 1)   # timer restarted from zero
    assert a == []


def test_gemma_says_not_using_then_rechecks():
    c, answers = Clock(), [(False, "just holding it"), (True, "scrolling")]
    m = PhoneMonitor(verifier=lambda jpg: answers.pop(0), clock=c, threaded=False)
    a, w = feed(m, c, PhoneMonitor.VERIFY_AFTER_S + 1)
    assert a == [] and w == [] and m.state == REJECTED and "not using" in m.describe()
    a, w = feed(m, c, PhoneMonitor.RECHECK_S)      # still holding -> asked again -> confirmed
    assert len(a) == 1 and "scrolling" in a[0] and m.state == CONFIRMED


def test_recheck_after_not_using_is_not_a_distraction():
    c, gate, calls = Clock(), threading.Event(), []

    def verifier(jpg):
        calls.append(jpg)
        if len(calls) == 1:
            return False, "just holding it"
        gate.wait(5)                                # the re-check is slow, like a real Gemma call
        return True, "scrolling"
    m = PhoneMonitor(verifier=verifier, clock=c, threaded=True)
    feed(m, c, PhoneMonitor.VERIFY_AFTER_S + 0.5)
    for _ in range(50):                             # first answer arrives from the background thread
        if m.state == REJECTED:
            break
        time.sleep(0.01)
        feed(m, c, 0.1)
    assert m.state == REJECTED and not m.distracted
    feed(m, c, PhoneMonitor.RECHECK_S)              # re-check starts and stays pending
    assert m.state == VERIFYING and m.rechecking
    assert not m.distracted and m.stats()["distracted"] is False and "not using" in m.describe()
    gate.set()
    a = []
    for _ in range(50):
        time.sleep(0.01)
        a += feed(m, c, 0.1)[0]
        if m.state == CONFIRMED:
            break
    assert m.state == CONFIRMED and m.distracted and len(a) == 1 and "scrolling" in a[0]


def test_gemma_down_or_slow_falls_back_to_camera():
    c = Clock()

    def broken(jpg):
        raise ConnectionError("ollama off")
    m = PhoneMonitor(verifier=broken, clock=c, threaded=False)
    a, _ = feed(m, c, PhoneMonitor.VERIFY_AFTER_S + 0.2)
    assert len(a) == 1 and "camera heuristic" in a[0] and "unavailable" in a[0]

    c2, gate = Clock(), threading.Event()
    slow = PhoneMonitor(verifier=lambda jpg: (gate.wait(5), (True, "late"))[1], clock=c2, threaded=True)
    feed(slow, c2, PhoneMonitor.VERIFY_AFTER_S + 0.2)
    assert slow.state == VERIFYING
    a, _ = feed(slow, c2, PhoneMonitor.VERIFY_TIMEOUT_S + 0.5)
    assert len(a) == 1 and "did not answer in time" in a[0]
    gate.set()


def test_phone_photo_crop():
    frame = np.zeros((720, 1280, 3), np.uint8)
    jpg = fb.phone_photo(frame, [(600, 300, 660, 400), (400, 100, 900, 719)])
    assert jpg[:2] == b"\xff\xd8"                  # a JPEG, in memory
    assert fb.phone_photo(frame, []) is None


class VisionSLM(BaseHTTPRequestHandler):
    def log_message(self, *a):
        pass

    def do_POST(self):
        VisionSLM.last = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
        body = json.dumps({"message": {"content": '{"using": "true", "reason": "typing on the phone"}'}}).encode()
        self.send_response(200)
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)


def test_verify_phone_sends_image_to_gemma():
    srv = HTTPServer(("127.0.0.1", 0), VisionSLM)
    threading.Thread(target=srv.serve_forever, daemon=True).start()
    b = fb.FocoosBackend.__new__(fb.FocoosBackend)
    b.slm_model, b.ollama_url, b.slm_timeout = "gemma4:e2b", f"http://127.0.0.1:{srv.server_port}", 3
    using, reason = b._verify_phone(b"\xff\xd8fakejpeg")
    srv.shutdown()
    assert using is True and reason == "typing on the phone"
    msg = VisionSLM.last["messages"][0]
    assert msg["images"] and VisionSLM.last["think"] is False and VisionSLM.last["format"] == "json"
