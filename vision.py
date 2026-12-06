"""Detection data + overlay drawing. Pure OpenCV/numpy, no Focoos needed (easy to test)."""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Optional

import cv2
import numpy as np

# COCO-17 keypoints (rtmo-*-coco order)
KP_NAMES = ["nose", "l_eye", "r_eye", "l_ear", "r_ear", "l_shoulder", "r_shoulder", "l_elbow", "r_elbow",
            "l_wrist", "r_wrist", "l_hip", "r_hip", "l_knee", "r_knee", "l_ankle", "r_ankle"]
SKELETON = [(0, 1), (0, 2), (1, 3), (2, 4), (5, 6), (5, 7), (7, 9), (6, 8), (8, 10), (5, 11), (6, 12), (11, 12),
            (11, 13), (13, 15), (12, 14), (14, 16)]

# BGR colours per class; anything else is grey
L_EAR, R_EAR, L_SHOULDER, R_SHOULDER, L_WRIST, R_WRIST = 3, 4, 5, 6, 9, 10

CLASS_COLORS = {"person": (91, 158, 46), "cell phone": (69, 69, 214), "bottle": (222, 111, 47),
                "cup": (222, 111, 47), "laptop": (160, 120, 60), "book": (60, 160, 200)}
POSE_COLOR = (80, 200, 255)


@dataclass
class Detection:
    label: str
    conf: float
    bbox: tuple[float, float, float, float]               # x1, y1, x2, y2 in frame pixels
    keypoints: Optional[np.ndarray] = None                 # (17, 3): x, y, score


@dataclass
class Scene:
    objects: list[Detection] = field(default_factory=list)   # from fai-detr-m-coco
    poses: list[Detection] = field(default_factory=list)     # from rtmo-s-coco (person box + keypoints)
    det_ms: float = 0.0
    pose_ms: float = 0.0

    def summary(self) -> dict:
        """Compact text-friendly summary for the SLM and the status line."""
        best: dict[str, float] = {}
        for o in self.objects:
            best[o.label] = max(best.get(o.label, 0.0), round(o.conf, 2))
        return {"objects": best, "people_with_pose": len(self.poses), "phone_in_hand": phone_in_hand(self)}


def main_pose(scene: Scene) -> Optional[Detection]:
    if not scene.poses:
        return None
    return max(scene.poses, key=lambda p: (p.bbox[2] - p.bbox[0]) * (p.bbox[3] - p.bbox[1]))


def head_ratio(k: Optional[np.ndarray], kp_thr: float = 0.3) -> Optional[float]:
    """Ear height above the shoulder line, divided by shoulder width (from focus_coach.py).
    Bigger = head held higher. Drops when the student slouches or leans into the screen.
    Uses whichever ears are visible; needs both shoulders. None if not measurable."""
    if k is None or len(k) < 7 or min(k[5, 2], k[6, 2]) < kp_thr:
        return None
    ears = [float(k[i, 1]) for i in (3, 4) if k[i, 2] >= kp_thr]
    width = abs(float(k[5, 0] - k[6, 0]))
    if not ears or width < 1.0:
        return None
    shoulder_y = float(k[5, 1] + k[6, 1]) / 2
    return (shoulder_y - sum(ears) / len(ears)) / width


HAND_MARGIN = 0.2   # wrist within 0.2 x shoulder width of the phone box = "in hand" (a phone on the desk is not)


def phone_in_hand(scene: Scene, kp_thr: float = 0.3, margin: float | None = None) -> bool:
    """Heuristic: a wrist keypoint is on (or right next to) a phone box.
    A phone lying on the desk away from the hands does not count."""
    margin = HAND_MARGIN if margin is None else margin
    pose = main_pose(scene)
    phones = [o for o in scene.objects if o.label == "cell phone"]
    if pose is None or pose.keypoints is None or not phones:
        return False
    k = pose.keypoints
    sw = float(np.hypot(*(k[5, :2] - k[6, :2]))) if min(k[5, 2], k[6, 2]) >= kp_thr else 80.0
    for wi in (9, 10):
        if k[wi, 2] < kp_thr:
            continue
        x, y = k[wi, :2]
        for ph in phones:
            x1, y1, x2, y2 = ph.bbox
            dx, dy = max(x1 - x, 0, x - x2), max(y1 - y, 0, y - y2)
            if np.hypot(dx, dy) < margin * max(sw, 1.0):
                return True
    return False


def _label(img, text, x, y, color):
    font = cv2.FONT_HERSHEY_SIMPLEX
    scale = max(0.5, img.shape[1] / 1280 * 0.85)          # readable after the UI scales the frame down
    thick = 2
    (tw, th), base = cv2.getTextSize(text, font, scale, thick)
    y = max(th + 8, y)
    cv2.rectangle(img, (x, y - th - 8), (x + tw + 10, y + base - 2), color, -1)
    cv2.putText(img, text, (x + 5, y - 4), font, scale, (255, 255, 255), thick, cv2.LINE_AA)


def draw_scene(frame: np.ndarray, scene: Scene, show_boxes: bool = True, show_pose: bool = True,
               kp_thr: float = 0.3) -> np.ndarray:
    """Draw Focoos boxes with 'label 87%' tags, and the RTMO skeleton. Returns a new image."""
    img = frame.copy()
    if show_boxes:
        for o in sorted(scene.objects, key=lambda d: d.conf):
            color = CLASS_COLORS.get(o.label, (140, 140, 140))
            x1, y1, x2, y2 = map(int, o.bbox)
            cv2.rectangle(img, (x1, y1), (x2, y2), color, 2)
            _label(img, f"{o.label} {o.conf * 100:.0f}%", x1, y1, color)
    if show_pose:
        for p in scene.poses:
            if p.keypoints is None:
                continue
            k = p.keypoints
            for a, b in SKELETON:
                if k[a, 2] >= kp_thr and k[b, 2] >= kp_thr:
                    cv2.line(img, (int(k[a, 0]), int(k[a, 1])), (int(k[b, 0]), int(k[b, 1])), POSE_COLOR, 2,
                             cv2.LINE_AA)
            for i in range(len(k)):
                if k[i, 2] >= kp_thr:
                    r = 3 + int(3 * min(1.0, float(k[i, 2])))     # bigger dot = more confident
                    cv2.circle(img, (int(k[i, 0]), int(k[i, 1])), r, (255, 255, 255), -1, cv2.LINE_AA)
            x1, y1, _, _ = map(int, p.bbox)
            visible = int((k[:, 2] >= kp_thr).sum())
            _label(img, f"pose {p.conf * 100:.0f}%  {visible}/17 pts", x1 + 4, y1 + 40, (60, 140, 200))
    return img


# ----------------------------------------------------------------------------- fake scene (tests, --fake)
def fake_scene(t: float, w: int = 1280, h: int = 720) -> tuple[np.ndarray, Scene]:
    """A drawn person holding a phone, plus the detections a model would return for it."""
    img = np.full((h, w, 3), (52, 44, 38), np.uint8)
    cx = int(w / 2 + 60 * np.sin(t * 0.8))
    head = (cx, 250)
    ls, rs = (cx - 150, 420), (cx + 150, 420)
    le, re = (cx - 190, 560), (cx + 170, 560)
    lw, rw = (cx - 120, 650), (cx + 70, 470)
    cv2.circle(img, head, 85, (170, 150, 120), -1)
    cv2.rectangle(img, (cx - 160, 400), (cx + 160, h), (150, 130, 105), -1)
    for a, b in ((ls, le), (le, lw), (rs, re), (re, rw)):
        cv2.line(img, a, b, (150, 130, 105), 40)
    phone = (rw[0] - 30, rw[1] - 90, rw[0] + 30, rw[1] + 10)
    cv2.rectangle(img, phone[:2], phone[2:], (40, 40, 40), -1)
    cv2.putText(img, "TEST IMAGE (--fake)", (30, h - 30), cv2.FONT_HERSHEY_SIMPLEX, 0.9, (200, 200, 200), 2)
    kps = np.array([[head[0], head[1] + 10, 0.95], [head[0] - 30, head[1] - 15, 0.9], [head[0] + 30, head[1] - 15, 0.9],
                    [head[0] - 70, head[1], 0.7], [head[0] + 70, head[1], 0.7], [*ls, 0.92], [*rs, 0.93],
                    [*le, 0.8], [*re, 0.85], [*lw, 0.6], [*rw, 0.88], [cx - 110, h - 5, 0.2], [cx + 110, h - 5, 0.2],
                    [0, 0, 0.0], [0, 0, 0.0], [0, 0, 0.0], [0, 0, 0.0]], dtype=np.float32)
    person_box = (cx - 230, 150, cx + 230, h - 2)
    scene = Scene(objects=[Detection("person", 0.94, person_box), Detection("cell phone", 0.81, phone),
                           Detection("laptop", 0.42, (cx + 260, 560, cx + 560, h - 2))],
                  poses=[Detection("person", 0.91, person_box, kps)], det_ms=0.0, pose_ms=0.0)
    return img, scene
