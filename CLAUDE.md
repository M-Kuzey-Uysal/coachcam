# CoachCAM: developer guide (for Claude Code and contributors)

This file gives a new Claude session or a new contributor the whole context in one read.
Read **Contracts** and **Rules** before changing anything. The user-facing overview is in `README.md`.

## Context

- **Event:** CaLLMe Champ, "The Hackathon on AI in Small Spaces", 5 December 2026, Politecnico di Torino.
  Organised by IEEE-HKN Mu Nu and MALTO, sponsored by Focoos AI. Theme: small models for real-world apps.
  Tracks: Sustainability, Learning & Studying, Health & Well-being. Running the models on your own laptop earned bonus
  points.
- **Product:** "the desk coach that explains itself". A desk camera tracks focus, breaks, phone use, posture and
  presence, and every nudge says *why*, the way Focoos describes its own product ("the alarm that explains itself").
  Everything runs on the laptop, offline, and no frame is ever saved.
- **Demo goals:** live detections with confidences and the pose skeleton; "Pomodoro 25-10" in the chat starts the
  timer; a phone on the desk stays silent while a phone in use triggers a warning; every alert explains itself; small,
  local models with visible FPS and latency.

## Pipeline

```
OpenCV camera (CameraWorker, QThread; MJPG, optional 180° flip / mirror)
  ├─ rtmo-s-coco      (Focoos, 17 COCO keypoints)            every frame
  └─ fai-detr-m-coco  (Focoos, objects)                      every `detector_every` frames
        ↓  Scene: boxes + confidences + keypoints   (inference at 640 px, scaled back to the frame)
     draw_scene()      boxes, "label 87%", skeleton
     PhoneMonitor      wrist on phone → hold 5 s → cropped photo to gemma4:e2b (background thread) → alert + repeats
     Session           posture calibration + slouch, phone/slouch/away seconds, one-shot nudges
     summary()         {"objects", "phone_in_hand", "session", "phone", "posture"}
        ↓  status = {state, info, scene, alert?, warning?}
     MainWindow        PresenceGuard (auto-pause / resume), notification bar, timer, chat
        ↑
     gemma4:e2b (Ollama) ← chat text + timer state + scene summary → {"reply", "actions"}
```

## Files

| File | Role |
| --- | --- |
| `app.py` | PySide6 window. `CameraWorker` (QThread: open/reconnect camera, flip, focus control, calls the backend), `VideoView` (frame + state chip, Focus view), `NotificationBar` (live bar: phone / away / posture / nudge / camera), `MainWindow` (timer, chat, themes, shortcuts), `THEMES` + `make_qss()` (light/dark), CLI in `__main__`. |
| `backend.py` | **Integration contract** (`Backend`), rule-based `parse_command` (English + Turkish), `MockBackend`, `FakeVisionBackend` (`--fake`). |
| `focoos_backend.py` | Real backend: loads Focoos models in the background, runs them per frame, applies `PHONE_MIN_CONF`, feeds `PhoneMonitor` and `Session`, crops the phone photo (`phone_photo`), calls Ollama for chat (`chat`) and the image check (`_verify_phone`). |
| `vision.py` | `Detection`, `Scene`, `draw_scene()`, `main_pose()`, `phone_in_hand()` (`HAND_MARGIN`), `head_ratio()` (posture measure), `fake_scene()`. Pure OpenCV/NumPy. |
| `phone_monitor.py` | `PhoneMonitor` state machine: idle → tracking → verifying → confirmed / rejected. `distracted` property, `describe()` / `stats()` for the UI. Injectable verifier and clock. |
| `session.py` | `Session`: 5 s upright calibration, slouch detection with grace, one chat nudge per episode (60 s cooldown) + `warning` every 5 s, phone/slouch/away seconds, `posture_status()`. |
| `presence.py` | `PresenceGuard`: nobody for 3 s → pause a running FOCUS timer; back for 5 s → resume. Leaving during the countdown cancels it; manual timer control resets it. |
| `pomodoro.py` | Monotonic-clock timer with `history` segments (completed, skipped, paused, away, manual break, reset). `pause(note, rewind_s)`, `set_remaining()`. |
| `dialogs.py` | History window (timeline + table, follows the theme via `set_theme`) and `parse_clock_input`. |
| `tests/` | 28 tests: timer, commands, drawing, Focoos backend with fake models, SLM JSON + fallback, Session, PhoneMonitor (timing, Gemma yes/no/timeout, real HTTP request to a fake server), PresenceGuard. |
| `run.bat` | First run: creates `.venv` with Python 3.12 (uv if present, else `py -3.12`), installs Focoos, then `requirements.txt`, then swaps CPU torch for the CUDA (cu128) build of the same version when an NVIDIA GPU is present. |

## Contracts

**Backend interface** (`backend.py`). The UI only calls these; extend them without breaking them.

- `process_frame(frame_bgr) -> (annotated_bgr, status)`: runs in the camera thread. `status` keys:
  - `state`: `FOCUS` / `DISTRACTED` / `SLOUCH` / `AWAY` / `BREAK` / `LOADING` / `ERROR`
  - `info`: the line under the video (timings, phone text, posture text, labels)
  - `alert`: a coach nudge for the chat. Send it **once**, not every frame.
  - `warning`: a repeat warning (every 5 s while a phone is in use or a slouch continues): the UI flashes the bar and beeps. It never goes to the chat.
  - `scene`: summary dict. The UI reads `scene.phone` (state, in_hand_s, reason, verified_by_gemma, distracted, check_in_s) and `scene.posture` (state, slouch_run_s, warned, pct_of_upright).
- `chat(text, context) -> {"reply": str, "actions": [...]}`: runs in a worker thread. Allowed actions:
  `set_pomodoro{focus_min, break_min, start}`, `start`, `pause`, `reset`, `skip`, `break{minutes}`,
  `add_rule{text, every_min}`, `recalibrate`. Anything else is dropped (`_valid_actions`).
- `set_option(key, value)`: `threshold` (0–1), `phone_threshold`, `show_boxes`, `show_pose`, `reset`
  (Reset demo / Ctrl+R: clear counters and calibration), `recalibrate`.

**Focoos facts** (verified against the Focoos v0.25 source):

- NumPy input is treated as **RGB**: convert OpenCV's BGR with `cv2.cvtColor(..., cv2.COLOR_BGR2RGB)`.
- Call `model(rgb, threshold=0.4)`. Returns `FocoosDetections`; `.detections` is a list of `FocoosDet`.
- `FocoosDet`: `bbox [x1, y1, x2, y2]`, `conf`, `cls_id`, `label`; RTMO also has `keypoints [(x, y, score) × 17]`.
- Coordinates are in pixels of the image passed in. We infer at 640 px width and scale back with `1/scale`.
- Pretrained weights download from public.focoos.ai on first use, with no API key. Download them before a demo.
- Python 3.10–3.12. Focoos pins `opencv-python` and `numpy`; do not pin other versions.
- **On Windows pip installs CPU-only torch.** Keep the version Focoos chose and switch to its `+cu128` build
  with `--no-deps`. `run.bat` does this.
- `gemma4:e2b` supports a thinking mode; every request sends `"think": false` (faster, clean JSON) and `"format": "json"`.

## Rules

- Never call a model on the UI thread. Update the UI only through Qt signals.
- Never write a frame to disk. The phone photo stays in memory and goes only to the local Ollama.
- UI text is English. The chat understands English and Turkish.
- The user always gets an answer: if the SLM fails or returns broken JSON, `parse_command` answers instead.
  If the phone check times out or Ollama is down, the camera heuristic decides.
- No false alarms: every alert waits for a sustained behaviour and ignores short detection gaps (grace periods).
- No warnings during a break (the UI suppresses them).
- Windows camera: try `CAP_DSHOW`, then `CAP_MSMF`; reconnect automatically if the camera drops.
- Logic stays pure (injectable clock, no Qt) so it can be tested. Run `python -m pytest -q` after every change.

## Behaviour details

**Phone** (`phone_monitor.py`, `vision.phone_in_hand`)
- A phone box counts from `PHONE_MIN_CONF` = 0.5, independent of the Min confidence slider.
- "In hand" = a wrist keypoint within `HAND_MARGIN` × shoulder width (0.2) of the phone box. Otherwise "phone on desk (ok)".
- DISTRACTED only while held ≥ `MIN_HOLD_S` (1 s) and Gemma has not said "not using".
- At `VERIFY_AFTER_S` (5 s): crop around the person and phone (≤ 512 px JPEG) → Gemma → `{"using", "reason"}`.
  Yes: one chat alert ("Distracted: Phone in Hand (Gemma checked the camera): …") then `warning` every 5 s.
  No: grey bar "not in use", ask again after 15 s. Timeout 8 s or error: confirm by camera heuristic.
- Out of hand for more than `GRACE_S` (1.5 s) resets everything.

**Posture** (`session.py`, `vision.head_ratio`)
- `head_ratio` = (shoulder line − ear height) / shoulder width, so it does not depend on camera distance.
- The first 5 s with a visible person are the upright baseline (median). Slouch = ratio < 0.75 × baseline.
- After 5 s of slouching: one chat nudge (60 s cooldown) and an orange bar; `warning` every 5 s; 1.5 s grace.

**Presence** (`presence.py`)
- AWAY for 3 s while a FOCUS timer runs → `pause(note="away", rewind_s=3)` (the 3 s are given back) and a blue bar.
- Back → green countdown "Resuming the timer in 5 s…" → resume, "You were away 2 min 05 s", a note in the chat.

**Notification bar** (`app.NotificationBar`)
- Kinds: danger (phone in use), warn (phone in hand / nudges), info, away, success, posture. Priority: phone >
  away > posture > nudges. ✕ hides a topic until it clears. Windows tray notification when the window is in the background.

**Camera focus** (`app.CameraWorker`)
- F: autofocus on (stays on). L: lock (`CAP_PROP_AUTOFOCUS = 0`, read `CAP_PROP_FOCUS`). [ / ]: ±5 manual steps.
  The locked value is re-applied after a reconnect.

**UI**
- Focus view hides the camera image completely (solid panel) and shows a timer ring; detection keeps running.
- Dark mode: `THEMES["light" / "dark"]` + `make_qss()`, saved with `QSettings`; chat bubbles and History follow it.
- Click the clock while stopped or paused: `45` (focus length), `50/10` (focus/break), `12:30` (time left).
- Reset demo (Ctrl+R) resets timer, stats, history, rules, chat, view options, calibration and phone state.

## Status

- **Working and tested (unit tests):** UI logic, timer, chat actions, drawing, backend scaling and thresholds,
  phone monitor, posture, presence, SLM JSON handling against a fake Ollama server.
- **Run on real hardware:** Windows laptop, RTX 4050 Laptop GPU (6 GB), Arducam USB camera, Focoos models, gemma4:e2b.
- **Not validated:** thresholds on other people or camera positions; multiple people in view.

## Next steps

1. Desk-zone mask: a polygon mask applied with `cv2.bitwise_and` before inference, so background people are ignored.
2. Tune `infer_width` / `detector_every` from the `det` / `pose` milliseconds under the video; try ONNX/TensorRT export.
3. Optional: pause the timer while a phone is in use; an alarm budget and auto-break logic.
4. Proximity measure (leaning too close to the screen) from keypoints.

## Commands

```
run.bat                     real camera + Focoos + gemma4:e2b
run.bat --fake              test scene + fake detections (no camera or models needed)
run.bat --camera 1          another camera
run.bat --flip              upside-down camera (rotate 180°)
run.bat --no-mirror         no left-right mirror
run.bat --backend mock      UI only, no vision
run.bat --slm qwen3.5:4b    another Ollama model
python -m pytest -q         tests (with .venv active)
```
