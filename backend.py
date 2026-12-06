"""The ONLY file teammates need to touch to plug in the real system.

The UI talks to a Backend through two methods:

  process_frame(frame_bgr) -> (annotated_frame_bgr, status_dict)
      Called from the camera thread for every frame. Heavy work (Focoos) is fine here:
      it never blocks the window. status_dict keys the UI understands:
        "state":  str   e.g. "FOCUS", "DISTRACTED", "SLOUCH", "AWAY", "BREAK"   (shown on the video)
        "alert":  str   optional; a coach message to post in the chat (send once, not every frame)
        "info":   str   optional; small text shown under the video (e.g. "posture ok")

  chat(text, context) -> {"reply": str, "actions": [ ... ]}
      Called from a worker thread when the user sends a chat message. Slow SLM calls are fine.
      context = {"timer": {...}, "stats": {...}} so the model knows the current situation.
      actions the UI executes (all optional):
        {"type": "set_pomodoro", "focus_min": 25, "break_min": 10, "start": true}
        {"type": "start"} | {"type": "pause"} | {"type": "reset"} | {"type": "skip"}
        {"type": "break", "minutes": 5}      start a break now
        {"type": "add_rule", "text": "...", "every_min": 40}   shown as a chip; the backend owns the logic
        {"type": "recalibrate"}             re-measure the upright posture (UI calls set_option("recalibrate"))

To integrate: write a class with these two methods (e.g. RealBackend wrapping the
CoachCAM engine + Ollama) and pass it to run_app() in app.py. Nothing else changes.
"""
from __future__ import annotations

import random
import re
import time
from typing import Any

import numpy as np


class Backend:
    name = "base"

    def process_frame(self, frame_bgr: np.ndarray) -> tuple[np.ndarray, dict[str, Any]]:
        return frame_bgr, {}

    def chat(self, text: str, context: dict[str, Any]) -> dict[str, Any]:
        return {"reply": "", "actions": []}

    def set_option(self, key: str, value: Any) -> None:
        """UI controls: "threshold" (0-1), "show_boxes" (bool), "show_pose" (bool), "reset" (demo reset),
        "recalibrate" (measure the upright posture again)."""

    def close(self) -> None:
        pass


# ----------------------------------------------------------------------------- placeholder
def parse_command(text: str) -> dict[str, Any]:
    """Rule-based stand-in for the SLM. Understands English and Turkish."""
    low = text.lower().strip()

    m = re.search(r"(?:pomodoro\D*)?(\d{1,3})\s*[-/x:]\s*(\d{1,3})", low)
    if m and ("pomodoro" in low or re.fullmatch(r"\s*\d{1,3}\s*[-/x:]\s*\d{1,3}\s*", low)
              or "çalış" in low or "calis" in low or "work" in low or "study" in low):
        f, b = int(m.group(1)), int(m.group(2))
        if 1 <= f <= 180 and 1 <= b <= 60:
            return {"reply": f"Got it: {f} min focus, {b} min break. Timer started. "
                             f"I'll tell you when it's time to rest.",
                    "actions": [{"type": "set_pomodoro", "focus_min": f, "break_min": b, "start": True}]}
    if re.search(r"\bpomodoro\b", low):
        return {"reply": "Classic Pomodoro: 25 min focus, 5 min break. Timer started.",
                "actions": [{"type": "set_pomodoro", "focus_min": 25, "break_min": 5, "start": True}]}

    if re.search(r"(calibrat|kalibr)", low):
        return {"reply": "Recalibrating: sit upright and look at your screen for 5 seconds.",
                "actions": [{"type": "recalibrate"}]}

    m = re.search(r"(?:every|her)\s+(\d{1,3})\s*(?:min|minutes?|dk|dakika)", low)
    if m:
        return {"reply": f"Rule added: I'll remind you every {m.group(1)} minutes.",
                "actions": [{"type": "add_rule", "text": text.strip(), "every_min": int(m.group(1))}]}

    m = re.search(r"(\d{1,2})\s*(?:min|minutes?|dk|dakika)", low)
    if re.search(r"\b(break|mola|rest|dinlen)", low):
        mins = int(m.group(1)) if m else None
        return {"reply": f"Break started{f' for {mins} min' if mins else ''}. Stand up, stretch, drink water.",
                "actions": [{"type": "break", "minutes": mins}]}
    if re.search(r"\b(pause|stop|durdur|dur)\b", low):
        return {"reply": "Timer paused.", "actions": [{"type": "pause"}]}
    if re.search(r"\b(start|resume|continue|başla|basla|devam)\b", low):
        return {"reply": "Timer running. Focus mode on.", "actions": [{"type": "start"}]}
    if re.search(r"\b(reset|sıfırla|sifirla)\b", low):
        return {"reply": "Timer reset.", "actions": [{"type": "reset"}]}
    if re.search(r"\b(skip|atla|geç|gec)\b", low):
        return {"reply": "Skipped to the next phase.", "actions": [{"type": "skip"}]}
    if re.search(r"\b(status|durum|how am i|nasılım|nasilim|report|rapor|summary|özet|ozet)\b", low):
        return {"reply": "__STATUS__", "actions": []}
    if re.search(r"\b(hi|hello|hey|merhaba|selam)\b", low):
        return {"reply": "Hi! Tell me how you want to work, e.g. \"Pomodoro 25-10\".", "actions": []}
    return {"reply": "I'm a placeholder for now. Try \"Pomodoro 25-10\", \"take a 5 min break\", "
                     "\"remind me to drink water every 40 minutes\" or \"status\".", "actions": []}


class MockBackend(Backend):
    """Placeholder: passes frames through and answers chat with simple rules."""

    name = "mock"

    def __init__(self, think_s: float = 0.6):
        self.think_s = think_s
        self._last_alert = time.time()

    def process_frame(self, frame_bgr):
        status = {"state": "FOCUS", "info": "placeholder vision - real Focoos backend plugs in here"}
        return frame_bgr, status

    def chat(self, text, context):
        time.sleep(self.think_s + random.random() * 0.4)   # pretend the SLM is thinking
        out = parse_command(text)
        if out["reply"] == "__STATUS__":
            s, t = context.get("stats", {}), context.get("timer", {})
            out["reply"] = (f"You have focused {s.get('focus_min', 0)} min today with {s.get('breaks', 0)} breaks. "
                            f"Current phase: {t.get('phase', 'idle')}, {t.get('remaining', '--:--')} left.")
        return out


class FakeVisionBackend(MockBackend):
    """For --fake: draws the detections a Focoos model would return for the test image."""

    name = "fake vision + rules"

    def __init__(self, think_s: float = 0.6):
        super().__init__(think_s)
        self.threshold, self.show_boxes, self.show_pose = 0.4, True, True

    def set_option(self, key, value):
        if key == "threshold":
            self.threshold = float(value)
        elif key in ("show_boxes", "show_pose"):
            setattr(self, key, bool(value))

    def process_frame(self, frame_bgr):
        from vision import Scene, draw_scene, fake_scene, phone_in_hand
        _, scene = fake_scene(time.time(), frame_bgr.shape[1], frame_bgr.shape[0])
        scene = Scene([o for o in scene.objects if o.conf >= self.threshold],
                      [p for p in scene.poses if p.conf >= self.threshold])
        out = draw_scene(frame_bgr, scene, self.show_boxes, self.show_pose)
        labels = ", ".join(f"{o.label} {o.conf * 100:.0f}%" for o in scene.objects)
        state = "DISTRACTED" if phone_in_hand(scene) else ("FOCUS" if scene.poses else "AWAY")
        return out, {"state": state, "info": f"fake detections · {labels or 'nothing above threshold'}",
                     "scene": scene.summary()}
