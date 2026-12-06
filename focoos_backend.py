"""Real backend: Focoos vision (fai-detr-m-coco + rtmo-s-coco) and a local SLM (gemma4:e2b via Ollama).

Verified against the Focoos source (v0.25):
- numpy input is treated as RGB, so frames are converted from OpenCV's BGR first.
- model(image, threshold=...) returns FocoosDetections; .detections is a list of FocoosDet with
  bbox [x1, y1, x2, y2], conf, cls_id, label and (rtmo only) keypoints [(x, y, score) * 17],
  all in the pixel coordinates of the image passed in.
- Pretrained weights download from public.focoos.ai on first use, no API key.
"""
from __future__ import annotations

import base64
import json
import re
import threading
import time
from typing import Any

import cv2
import numpy as np

from backend import Backend, parse_command
from phone_monitor import PhoneMonitor
from session import Session
from vision import Detection, Scene, draw_scene, head_ratio, main_pose, phone_in_hand

ACTION_TYPES = {"set_pomodoro", "start", "pause", "reset", "skip", "break", "add_rule", "recalibrate"}

SLM_SYSTEM = """You are CoachCAM, a friendly study and desk-health coach that runs locally on a student's laptop.
A camera with small vision models (Focoos fai-detr-m-coco for objects, rtmo-s-coco for body keypoints) tells you
what it sees. You also see the Pomodoro timer state, and vision.session with this session's numbers in seconds:
session_s (total), phone_s (phone in hand), slouch_s (slouching vs. the upright calibration), away_s (not at the desk).
vision.phone tells you if the phone is in the user's hand right now and whether a photo check confirmed real use.
Answer the user in ONE or TWO short sentences, in the user's language. Mention concrete facts from the context
when useful. If the user asks for a report, summary or status: give 3 short lines with the numbers (in minutes
when over 60 s) and 2 concrete tips, all inside "reply".
If the user wants to change the timer, add actions. Reply ONLY with JSON:
{"reply": "<text>", "actions": [<zero or more actions>]}
Allowed actions:
{"type":"set_pomodoro","focus_min":25,"break_min":5,"start":true}
{"type":"start"} {"type":"pause"} {"type":"reset"} {"type":"skip"}
{"type":"break","minutes":5}
{"type":"add_rule","text":"<the rule in words>","every_min":40}
{"type":"recalibrate"}   (user wants to re-measure their upright posture)
Example: user "Pomodoro 25-10 ile çalışacağım" -> {"reply":"Tamam, 25 dk odak 10 dk mola. Başladık!",
"actions":[{"type":"set_pomodoro","focus_min":25,"break_min":10,"start":true}]}"""


PHONE_MIN_CONF = 0.5   # a "cell phone" box at >= 50% counts for DISTRACTED / phone warnings

PHONE_CHECK_PROMPT = """Look at this camera photo of a student at a desk.
Is the person ACTIVELY USING a smartphone right now? Actively using = holding it AND looking at the screen,
typing, scrolling or watching. Just touching it, moving it, or a phone lying on the desk = not using.
Reply ONLY with JSON: {"using": true or false, "reason": "<what you see, max 12 words>"}"""


def phone_photo(frame_bgr: np.ndarray, boxes: list, max_side: int = 512, pad: float = 0.15) -> bytes | None:
    """JPEG crop around the person and the phone (union of boxes + padding), longest side <= max_side.
    Kept in memory only and sent to the local Gemma: nothing is written to disk."""
    if not boxes:
        return None
    h, w = frame_bgr.shape[:2]
    x1 = min(b[0] for b in boxes); y1 = min(b[1] for b in boxes)
    x2 = max(b[2] for b in boxes); y2 = max(b[3] for b in boxes)
    px, py = (x2 - x1) * pad, (y2 - y1) * pad
    x1, y1 = int(max(0, x1 - px)), int(max(0, y1 - py))
    x2, y2 = int(min(w, x2 + px)), int(min(h, y2 + py))
    if x2 - x1 < 16 or y2 - y1 < 16:
        return None
    crop = frame_bgr[y1:y2, x1:x2]
    scale = max_side / max(crop.shape[:2])
    if scale < 1:
        crop = cv2.resize(crop, (int(crop.shape[1] * scale), int(crop.shape[0] * scale)),
                          interpolation=cv2.INTER_AREA)
    ok, jpg = cv2.imencode(".jpg", crop, [cv2.IMWRITE_JPEG_QUALITY, 85])
    return jpg.tobytes() if ok else None


def _valid_actions(actions: Any) -> list[dict]:
    out = []
    for a in actions if isinstance(actions, list) else []:
        if isinstance(a, dict) and a.get("type") in ACTION_TYPES:
            out.append(a)
    return out


class FocoosBackend(Backend):
    name = "focoos + slm"

    def __init__(self, det_model: str = "fai-detr-m-coco", pose_model: str = "rtmo-s-coco",
                 slm_model: str = "gemma4:e2b", ollama_url: str = "http://localhost:11434",
                 infer_width: int = 640, detector_every: int = 2, slm_timeout_s: float = 30.0):
        self.det_name, self.pose_name = det_model, pose_model
        self.slm_model, self.ollama_url, self.slm_timeout = slm_model, ollama_url.rstrip("/"), slm_timeout_s
        self.infer_width, self.detector_every = infer_width, max(1, detector_every)
        self.threshold = 0.4            # set from the UI slider (all objects + pose)
        self.phone_conf = PHONE_MIN_CONF   # phones count from this confidence, whatever the slider says
        self.show_boxes = True
        self.show_pose = True
        self.det = self.pose = None
        self.ready = False
        self.load_error = ""
        self.frame_i = 0
        self.scene = Scene()
        self.summary: dict = {}
        self.name = f"focoos + {slm_model}"
        self._init_session()
        threading.Thread(target=self._load, daemon=True, name="focoos-load").start()

    def _init_session(self) -> None:
        """Posture / phone / away tracking from focus_coach.py (see session.py), and the
        phone-use monitor that double-checks with a Gemma photo check (see phone_monitor.py)."""
        self.session = Session()
        self.phone = PhoneMonitor(verifier=self._verify_phone)

    # ------------------------------------------------------------------ loading
    def _load(self) -> None:
        try:
            from focoos import ModelManager
            t0 = time.time()
            self.det = ModelManager.get(self.det_name)
            self.pose = ModelManager.get(self.pose_name)
            self.ready = True
            print(f"[focoos] {self.det_name} + {self.pose_name} ready in {time.time() - t0:.1f}s")
        except Exception as exc:       # keep the UI alive and show the reason under the video
            self.load_error = f"{type(exc).__name__}: {exc}"
            print(f"[focoos] load failed: {self.load_error}")

    def set_option(self, key: str, value: Any) -> None:
        if key == "threshold":
            self.threshold = float(value)
        elif key == "show_boxes":
            self.show_boxes = bool(value)
        elif key == "show_pose":
            self.show_pose = bool(value)
        elif key == "phone_threshold":
            self.phone_conf = float(value)
        elif key == "reset":                      # "Reset demo" button: clear counters, calibrate again
            self.session.reset()
            self.phone.reset()
        elif key == "recalibrate":
            self.session.recalibrate()

    # ------------------------------------------------------------------ vision
    @staticmethod
    def _run(model, rgb, thr):
        res = model(rgb, threshold=thr)
        return res.detections or []

    def process_frame(self, frame_bgr: np.ndarray):
        if not self.ready:
            msg = f"Focoos failed to load: {self.load_error}" if self.load_error else \
                "loading Focoos models (first run downloads weights)..."
            return frame_bgr, {"state": "LOADING" if not self.load_error else "ERROR", "info": msg}

        h, w = frame_bgr.shape[:2]
        scale = self.infer_width / w
        small = cv2.resize(frame_bgr, (self.infer_width, int(h * scale))) if scale < 1 else frame_bgr
        if scale >= 1:
            scale = 1.0
        rgb = cv2.cvtColor(small, cv2.COLOR_BGR2RGB)
        inv = 1.0 / scale
        thr = self.threshold

        t0 = time.perf_counter()
        poses = []
        for d in self._run(self.pose, rgb, thr):
            if d.bbox is None or d.keypoints is None:
                continue
            k = np.asarray(d.keypoints, dtype=np.float32).reshape(-1, 3)
            k[:, :2] *= inv
            poses.append(Detection("person", float(d.conf or 0), tuple(v * inv for v in d.bbox), k))
        pose_ms = (time.perf_counter() - t0) * 1000

        objects, det_ms = self.scene.objects, self.scene.det_ms
        if self.frame_i % self.detector_every == 0:     # detector is heavier: every N frames
            t1 = time.perf_counter()
            phone_thr = getattr(self, "phone_conf", PHONE_MIN_CONF)
            objects = []
            for d in self._run(self.det, rgb, min(thr, phone_thr)):   # run low enough for both thresholds
                if d.bbox is None:
                    continue
                label, conf = (d.label or str(d.cls_id)).lower(), float(d.conf or 0)
                if conf >= (phone_thr if label == "cell phone" else thr):
                    objects.append(Detection(label, conf, tuple(v * inv for v in d.bbox)))
            det_ms = (time.perf_counter() - t1) * 1000
        self.frame_i += 1

        self.scene = Scene(objects=objects, poses=poses, det_ms=det_ms, pose_ms=pose_ms)
        out = draw_scene(frame_bgr, self.scene, self.show_boxes, self.show_pose)

        people = [o for o in objects if o.label == "person"]
        pose = main_pose(self.scene)
        in_hand = phone_in_hand(self.scene)

        # phone use: in hand -> (VERIFY_AFTER_S) Gemma photo check in the background -> alert + repeats
        def photo() -> bytes | None:
            boxes = [o.bbox for o in objects if o.label == "cell phone"]
            boxes += [pose.bbox] if pose is not None else [o.bbox for o in people[:1]]
            return phone_photo(frame_bgr, boxes)       # frame_bgr is the clean frame, without overlays
        events = self.phone.update(in_hand, photo)

        # DISTRACTED only while the phone is really in hand (a phone on the desk is fine)
        state, alert, posture = self.session.update(
            present=bool(people or poses), phone=self.phone.distracted,
            ratio=head_ratio(pose.keypoints) if pose is not None else None)
        phone_text = self.phone.describe()
        if self.phone.state == "idle" and any(o.label == "cell phone" for o in objects):
            phone_text = "phone on desk (ok)"

        self.summary = self.scene.summary()
        self.summary["session"] = self.session.stats()
        self.summary["phone"] = self.phone.stats()
        self.summary["posture"] = self.session.posture_status()
        labels = ", ".join(f"{k} {v * 100:.0f}%" for k, v in sorted(self.summary["objects"].items()))
        info = (f"det {det_ms:.0f} ms · pose {pose_ms:.0f} ms · {phone_text} · {posture} · "
                f"{labels or 'nothing above threshold'}")
        status = {"state": state, "info": info, "scene": self.summary}
        alerts = [a for a in (events.get("alert"), alert) if a]
        if alerts:
            status["alert"] = "\n".join(alerts)       # each alert is sent only once
        warnings = [w for w in (events.get("warning"), self.session.warning) if w]
        if warnings:
            status["warning"] = " ".join(warnings)    # phone / posture repeats every 5 s: bar flash + beep
        return out, status

    def _verify_phone(self, jpeg: bytes) -> tuple[bool, str]:
        """Ask gemma4:e2b (vision) whether the person in the photo is really using the phone.
        Runs in the PhoneMonitor's background thread. Raises on any failure (monitor falls back)."""
        import requests
        payload = {
            "model": self.slm_model,
            "messages": [{"role": "user", "content": PHONE_CHECK_PROMPT,
                          "images": [base64.b64encode(jpeg).decode("ascii")]}],
            "stream": False, "format": "json", "keep_alive": "60m", "think": False,
            "options": {"temperature": 0, "num_predict": 60},
        }
        t0 = time.perf_counter()
        r = requests.post(f"{self.ollama_url}/api/chat", json=payload, timeout=self.slm_timeout)
        r.raise_for_status()
        raw = r.json().get("message", {}).get("content", "")
        m = re.search(r"\{.*\}", raw, re.S)
        data = json.loads(m.group(0) if m else raw)
        using = data.get("using")
        if isinstance(using, str):
            using = using.strip().lower() in ("true", "yes", "1")
        print(f"[phone] gemma check {time.perf_counter() - t0:.1f}s -> using={using} ({data.get('reason', '')})")
        return bool(using), str(data.get("reason", "")).strip()

    # ------------------------------------------------------------------ SLM
    def chat(self, text: str, context: dict) -> dict:
        import requests
        ctx = dict(context)
        ctx["vision"] = self.summary
        payload = {
            "model": self.slm_model,
            "messages": [{"role": "system", "content": SLM_SYSTEM},
                         {"role": "user", "content": f"Context: {json.dumps(ctx, ensure_ascii=False)}\n"
                                                     f"User: {text}"}],
            "stream": False, "format": "json", "keep_alive": "60m", "think": False,
            "options": {"temperature": 0.4, "num_predict": 300},
        }
        try:
            r = requests.post(f"{self.ollama_url}/api/chat", json=payload, timeout=self.slm_timeout)
            r.raise_for_status()
            raw = r.json().get("message", {}).get("content", "")
            m = re.search(r"\{.*\}", raw, re.S)
            data = json.loads(m.group(0) if m else raw)
            reply = str(data.get("reply", "")).strip()
            actions = _valid_actions(data.get("actions"))
            if reply:
                return {"reply": reply, "actions": actions}
        except Exception as exc:
            print(f"[slm] {self.slm_model} failed, using rule fallback: {exc}")
        out = parse_command(text)                      # never leave the user without an answer
        if out["reply"] == "__STATUS__":
            s, v = context.get("stats", {}), self.session.stats()
            out["reply"] = (f"Focused {s.get('focus_min', 0)} min, {s.get('breaks', 0)} breaks so far. "
                            f"This session: phone in hand {v['phone_s']} s, slouching {v['slouch_s']} s, "
                            f"away {v['away_s']} s.")
        return out
