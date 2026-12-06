import json
import sys
import threading
from http.server import BaseHTTPRequestHandler, HTTPServer
from pathlib import Path
from types import SimpleNamespace

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import focoos_backend as fb  # noqa: E402
from vision import draw_scene, fake_scene, phone_in_hand  # noqa: E402


class FakeModel:
    """Mimics a Focoos model: model(rgb, threshold=...) -> object with .detections."""

    def __init__(self, dets):
        self.dets = dets
        self.calls = []

    def __call__(self, rgb, threshold=0.5):
        self.calls.append((rgb.shape, threshold))
        return SimpleNamespace(detections=[d for d in self.dets if d.conf >= threshold])


def make_backend(url="http://127.0.0.1:1"):
    b = fb.FocoosBackend.__new__(fb.FocoosBackend)   # skip the real model download
    b.det_name, b.pose_name = "fai-detr-m-coco", "rtmo-s-coco"
    b.slm_model, b.ollama_url, b.slm_timeout = "gemma4:e2b", url, 3
    b.infer_width, b.detector_every = 640, 1
    b.threshold, b.show_boxes, b.show_pose = 0.4, True, True
    b.phone_conf = fb.PHONE_MIN_CONF
    b.frame_i, b.load_error, b.ready = 0, "", True
    b.scene, b.summary = fb.Scene(), {}
    b._init_session()
    kps = [(300, 100, 0.9), (290, 90, 0.9), (310, 90, 0.9), (280, 95, 0.8), (320, 95, 0.8), (250, 160, 0.9),
           (350, 160, 0.9), (240, 220, 0.8), (360, 220, 0.8), (260, 260, 0.7), (352, 182, 0.9)] + [(0, 0, 0.0)] * 6
    b.pose = FakeModel([SimpleNamespace(bbox=[200, 50, 400, 359], conf=0.9, keypoints=kps, label="person", cls_id=0)])
    b.det = FakeModel([SimpleNamespace(bbox=[200, 50, 400, 359], conf=0.93, label="person", cls_id=0),
                       SimpleNamespace(bbox=[340, 160, 370, 200], conf=0.78, label="cell phone", cls_id=67),
                       SimpleNamespace(bbox=[0, 0, 10, 10], conf=0.2, label="cup", cls_id=41)])
    return b


def test_draw_and_heuristic():
    img, scene = fake_scene(0.0)
    out = draw_scene(img, scene)
    assert out.shape == img.shape and not np.array_equal(out, img)
    assert phone_in_hand(scene)
    assert scene.summary()["objects"]["cell phone"] == 0.81


class _Clock:
    t = 0.0

    def __call__(self):
        return self.t


def run_frames(b, frame, clock, seconds):
    status = {}
    for _ in range(int(round(seconds * 10))):
        clock.t += 0.1
        _, status = b.process_frame(frame)
    return status


def test_process_frame_scales_back_and_thresholds():
    from phone_monitor import PhoneMonitor
    b = make_backend()
    c = _Clock()
    b.phone = PhoneMonitor(verifier=lambda jpg: (True, "x"), clock=c, threaded=False)
    frame = np.zeros((720, 1280, 3), np.uint8)
    out, status = b.process_frame(frame)
    assert out.shape == frame.shape
    assert b.det.calls[0][0] == (360, 640, 3)          # inference ran at 640 px
    phone = [o for o in b.scene.objects if o.label == "cell phone"][0]
    assert phone.bbox == (680, 320, 740, 400)          # boxes scaled back to the 1280 frame
    assert "cup" not in status["scene"]["objects"]     # below the 40% threshold
    assert status["scene"]["phone_in_hand"] is True     # wrist on the phone...
    assert status["state"] == "FOCUS"                  # ...but just picked up: not a distraction yet
    assert "cell phone 78%" in status["info"]
    assert "calibrating posture" in status["info"]     # first seconds = upright calibration
    assert status["scene"]["session"]["posture_calibrated"] is False
    status = run_frames(b, frame, c, 1.2)               # held > 1 s -> DISTRACTED
    assert status["state"] == "DISTRACTED"
    b.set_option("threshold", 0.8)
    status = run_frames(b, frame, c, 0.2)
    assert "cell phone" in status["scene"]["objects"]           # 78% < 80% slider, but phones use their own 50%
    assert status["state"] == "DISTRACTED"
    b.set_option("phone_threshold", 0.8)
    status = run_frames(b, frame, c, 2.0)               # phone gone for > 1.5 s grace
    assert "cell phone" not in status["scene"]["objects"]
    assert status["state"] == "FOCUS"


def test_phone_on_desk_is_not_a_distraction():
    from phone_monitor import PhoneMonitor
    b = make_backend()
    c = _Clock()
    b.phone = PhoneMonitor(verifier=lambda jpg: (True, "x"), clock=c, threaded=False)
    b.det.dets[1].bbox = [520, 300, 570, 330]           # phone lying on the desk, away from both wrists
    status = run_frames(b, np.zeros((720, 1280, 3), np.uint8), c, 8)
    assert "cell phone" in status["scene"]["objects"]
    assert status["state"] == "FOCUS" and "alert" not in status
    assert "phone on desk (ok)" in status["info"]


def test_loading_state():
    b = make_backend()
    b.ready = False
    _, status = b.process_frame(np.zeros((100, 100, 3), np.uint8))
    assert status["state"] == "LOADING"


class SLM(BaseHTTPRequestHandler):
    def log_message(self, *a):
        pass

    def do_POST(self):
        req = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
        SLM.last = req
        content = json.dumps({"reply": "Tamam, 25/10 başladı.", "actions": [
            {"type": "set_pomodoro", "focus_min": 25, "break_min": 10, "start": True}, {"type": "hack"}]})
        body = json.dumps({"message": {"content": content}}).encode()
        self.send_response(200)
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)


def test_slm_json_actions_and_fallback():
    srv = HTTPServer(("127.0.0.1", 0), SLM)
    threading.Thread(target=srv.serve_forever, daemon=True).start()
    b = make_backend(f"http://127.0.0.1:{srv.server_port}")
    b.summary = {"objects": {"person": 0.93}}
    out = b.chat("Pomodoro 25-10 ile çalışacağım", {"timer": {"phase": "idle"}})
    assert out["reply"].startswith("Tamam")
    assert out["actions"] == [{"type": "set_pomodoro", "focus_min": 25, "break_min": 10, "start": True}]
    assert SLM.last["model"] == "gemma4:e2b" and SLM.last["format"] == "json"
    assert SLM.last["think"] is False                         # gemma4 answers directly, no thinking text
    assert "person" in SLM.last["messages"][1]["content"]   # vision summary reaches the SLM
    srv.shutdown()
    down = make_backend("http://127.0.0.1:1")                # no server: rule fallback still answers
    assert down.chat("mola ver", {})["actions"][0]["type"] == "break"


def test_phone_flow_through_process_frame():
    from phone_monitor import PhoneMonitor

    class Clock:
        t = 0.0

        def __call__(self):
            return self.t
    c, photos = Clock(), []
    b = make_backend()
    b.phone = PhoneMonitor(verifier=lambda jpg: (photos.append(jpg) or True, "scrolling"), clock=c,
                           threaded=False)
    frame = np.zeros((720, 1280, 3), np.uint8)
    alerts, warnings = [], []
    n = int((PhoneMonitor.VERIFY_AFTER_S + PhoneMonitor.WARN_EVERY_S + 2) * 10)
    for _ in range(n):                         # phone in hand at 10 fps: check, then 1 repeat
        c.t += 0.1
        _, st = b.process_frame(frame)
        alerts += [st["alert"]] if "alert" in st else []
        warnings += [st["warning"]] if "warning" in st else []
    assert len(photos) == 1 and photos[0][:2] == b"\xff\xd8"
    assert len(alerts) == 1 and "scrolling" in alerts[0]
    assert len(warnings) == 1                  # confirmed at VERIFY_AFTER_S, one repeat WARN_EVERY_S later
    assert st["scene"]["phone"]["state"] == "confirmed" and "IN USE" in st["info"]
