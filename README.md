# CoachCAM: the desk coach that explains itself

CoachCAM is a study coach that runs entirely on your laptop. A camera on your desk watches how you work.
Small vision models track your phone use, posture and presence, a small language model answers you in a
chat, and every nudge tells you **why** it was sent. A Pomodoro timer ties it together. No cloud, no
internet connection, and no camera frame is ever saved.

Built in one day at **CaLLMe Champ: The Hackathon on AI in Small Spaces** (Politecnico di Torino, 5 December 2026),
organised by IEEE-HKN Mu Nu Chapter and MALTO (Machine Learning @ PoliTo) with Focoos AI. Track: **Learning & Studying**.

![CoachCAM main window: Focoos detections, pose skeleton, a phone-use warning confirmed by Gemma, Pomodoro timer and coach chat](docs/screenshots/main.png)

---

## Features

- **Phone in hand, not phone on desk.** Focoos finds the phone and your wrists. A phone lying on the desk is fine
  ("phone on desk (ok)"). If you hold it for 5 seconds, a cropped photo is sent to a local vision-language model
  (Gemma) to confirm you are really using it. Only then a red **"Distracted: Phone in Hand"** bar appears, repeating
  with a beep every 5 seconds until you put it down.
- **Posture.** The first 5 seconds calibrate *your* upright posture. Slouching for 5 seconds shows an orange bar
  ("your head is at 61% of your upright height") that repeats every 5 seconds until you sit up.
- **Auto-pause when you leave.** Nobody at the desk for 3 seconds pauses the focus timer. When you come back, it
  counts down 5 seconds and resumes exactly where it stopped. Breaks keep running.
- **Coach chat with a small language model.** Type *"Pomodoro 25-10"*, *"take a 5 min break"* or *"session report"*.
  The model replies in one or two sentences and controls the timer through validated JSON actions. English and Turkish
  both work.
- **Every alert explains itself:** detection confidence, how long, and Gemma's reason (*"Gemma: scrolling on the
  screen"*). Live model timings and FPS sit under the video.
- **Focus view** hides the camera image completely while detection keeps running.
- **Dark mode** (Ctrl+D), remembered between sessions. **History** window with a timeline of focus blocks and breaks.
  **Windows notifications** when the app is in the background.
- **Camera helpers for the real world:** rotate an upside-down camera, MJPG for full frame rate, autofocus with a
  manual lock (F, then L) and fine-tuning ([ and ]).

| Dark mode, posture warning | Focus view, back at the desk | History |
| --- | --- | --- |
| ![Dark mode with a slouch warning](docs/screenshots/dark_mode.png) | ![Focus view hides the camera, the timer resumes after you return](docs/screenshots/focus_view.png) | ![Timeline and table of focus blocks and breaks](docs/screenshots/history.png) |

*Screenshots are rendered with the built-in `--fake` test scene, with example chat messages.*

---

## How it works

```mermaid
flowchart LR
    CAM[USB / laptop camera<br/>OpenCV, MJPG] --> CT[Camera thread]
    CT --> POSE[Focoos rtmo-s-coco<br/>17 body keypoints<br/>every frame]
    CT --> DET[Focoos fai-detr-m-coco<br/>objects: person, cell phone...<br/>every 2nd frame]
    POSE --> RULES
    DET --> RULES[Rules with time filters<br/>phone in hand, posture,<br/>presence]
    RULES -->|phone held 5 s:<br/>cropped photo, in memory| VLM[gemma4:e2b via Ollama<br/>is the phone really used?]
    VLM --> RULES
    RULES --> UI[PySide6 window<br/>video, notification bar,<br/>Pomodoro timer]
    CHAT[Chat message] --> SLM[gemma4:e2b via Ollama<br/>JSON reply + actions]
    UI -. timer state + scene summary .-> SLM
    SLM --> UI
```

The design follows one idea: **fast rules for what happens every frame, a language model only when it is triggered.**

- **Every frame (milliseconds):** the vision models and simple, testable rules decide the state: FOCUS, DISTRACTED,
  SLOUCH or AWAY. Short detection gaps are ignored (1.5 s grace), so one missed frame never causes an alert.
- **Only on a trigger (1–3 s):** Gemma runs when you send a chat message, or once when a phone has been held for
  5 seconds. If it is slow (8 s) or Ollama is not running, the camera rules decide on their own and the chat falls back
  to a rule-based parser. The user always gets an answer.
- **Everything heavy runs off the UI thread:** camera and models in a `QThread`, chat in a thread pool, the phone check
  in its own thread, so the window never freezes.

### Models

| Model | Source | Task in CoachCAM |
| --- | --- | --- |
| `fai-detr-m-coco` | [Focoos AI](https://github.com/FocoosAI/focoos) | Object detection: person, cell phone, laptop… |
| `rtmo-s-coco` | Focoos AI | 17-point body pose: wrists for "phone in hand", ears and shoulders for posture |
| `gemma4:e2b` (4-bit, about 4.6 GB) | [Ollama](https://ollama.com/library/gemma4) | Coach chat, and the yes/no image check for phone use |

All three fit in 6 GB of VRAM together. Inference runs at 640 px width, and boxes and keypoints are scaled back to the
camera frame.

---

## Requirements

- **Windows 10/11.** Developed and demoed on a Windows laptop with an NVIDIA RTX 4050 Laptop GPU (6 GB) and an
  Arducam USB camera. The Python code is cross-platform; `run.bat` is Windows-only.
- **Python 3.12**, installed for you by [uv](https://docs.astral.sh/uv/), or from python.org.
- **[Ollama](https://ollama.com)** with the Gemma model: `ollama pull gemma4:e2b`
- An NVIDIA GPU is strongly recommended. It runs on CPU too, much slower.
- A webcam. Without one, try `--fake`.

## Installation

### Quick start (Windows)

```powershell
winget install astral-sh.uv          # once, then reopen the terminal
ollama pull gemma4:e2b               # once, about 4.6 GB
git clone https://github.com/M-Kuzey-Uysal/coachcam.git
cd coachcam
.\run.bat                            # first run creates .venv and installs everything
```

On the first run, `run.bat` creates a Python 3.12 environment, installs Focoos and the requirements, and, if an
NVIDIA GPU is present, swaps the CPU-only PyTorch that pip installs on Windows for the CUDA build of the same version.
The Focoos model weights download automatically the first time the app starts (no API key needed).

### Manual installation

```powershell
uv venv --python 3.12
.venv\Scripts\activate
uv pip install "focoos @ git+https://github.com/FocoosAI/focoos.git"
uv pip install -r requirements.txt

# Windows + NVIDIA: pip gives you CPU-only torch. Check:
python -c "import torch; print(torch.__version__, torch.cuda.is_available())"
# If it prints "+cpu ... False", reinstall the SAME version as a CUDA build, e.g. for 2.7.1:
uv pip install --reinstall --no-deps torch==2.7.1+cu128 torchvision==0.22.1+cu128 --index-url https://download.pytorch.org/whl/cu128
```

Install Focoos **before** the requirements: it pins its own versions of numpy, opencv-python and torch.

---

## Usage

```powershell
.\run.bat                      # camera 0, Focoos + gemma4:e2b
.\run.bat --camera 1           # another camera (e.g. a USB camera)
.\run.bat --flip               # camera mounted upside down: rotate 180°
.\run.bat --fake               # animated test scene, no camera or models needed
```

| Option | Meaning |
| --- | --- |
| `--camera N` | Camera index (default `0`). Can also be switched in the app. |
| `--flip` | Rotate the image 180° before detection. |
| `--no-mirror` | Do not mirror the image left-right. |
| `--fake` | Test scene with fake detections, for trying the UI without a camera. |
| `--backend auto\|focoos\|mock` | `mock` = UI and rule-based chat only, no vision. |
| `--slm MODEL` | Another Ollama model for the coach, e.g. `qwen3.5:4b`. The phone photo check needs a model that accepts images. |
| `--ollama URL` | Ollama server (default `http://localhost:11434`). |

### Keyboard shortcuts

| Key | Action |
| --- | --- |
| **F** | Autofocus on. Hold still in your working position, then… |
| **L** | …lock the focus there, so it stops hunting. |
| **[** / **]** | Fine-tune the locked focus. |
| **Ctrl+D** | Dark / light mode. |
| **Ctrl+R** | Reset demo: timer, stats, history, chat, calibration. |

Single-letter shortcuts are ignored while you type in the chat.

### Talking to the coach

- `Pomodoro 25-10`, `I'll study with pomodoro 50-10`, or `50/10`: set and start the timer
- `take a 5 min break`, `pause`, `resume`, `skip`, `reset`
- `remind me to drink water every 40 minutes`: adds a rule chip
- `session report` (or `status`): a 3-line summary of focus, phone, slouch and away time, plus 2 tips
- `recalibrate`: measure your upright posture again
- Turkish works too: `Pomodoro 25-10 ile çalışacağım`, `mola ver`, `durdur`, `devam`

**Demo tip:** pause the timer, click the big clock, type `0:10`, press Enter and resume. The phase changes in 10 seconds.

---

## Configuration

All thresholds are plain constants at the top of their class. Restart the app after changing them.

| Setting | Default | File | Meaning |
| --- | --- | --- | --- |
| `PhoneMonitor.VERIFY_AFTER_S` | 5 s | `phone_monitor.py` | Phone in hand this long → Gemma photo check |
| `PhoneMonitor.WARN_EVERY_S` | 5 s | `phone_monitor.py` | Repeat warning period while the phone stays in hand |
| `PhoneMonitor.MIN_HOLD_S` | 1 s | `phone_monitor.py` | Hold at least this long before the state becomes DISTRACTED |
| `PhoneMonitor.RECHECK_S` | 15 s | `phone_monitor.py` | Gemma said "not using": ask again after this long |
| `PhoneMonitor.VERIFY_TIMEOUT_S` | 8 s | `phone_monitor.py` | No answer from Gemma: trust the camera rule |
| `PHONE_MIN_CONF` | 0.5 | `focoos_backend.py` | Phone detection confidence that counts (independent of the slider) |
| `HAND_MARGIN` | 0.2 | `vision.py` | Wrist within 0.2 × shoulder width of the phone box = "in hand" |
| `Session.CALIB_S` | 5 s | `session.py` | Upright posture calibration at the start |
| `Session.SLOUCH_RATIO` | 0.75 | `session.py` | Slouch = head height below 75% of your calibration |
| `Session.SLOUCH_ALERT_S` | 5 s | `session.py` | Slouching this long → nudge and posture bar |
| `Session.WARN_EVERY_S` | 5 s | `session.py` | Repeat posture warning period |
| `PresenceGuard.LEAVE_S` | 3 s | `presence.py` | Nobody visible this long → pause the focus timer |
| `PresenceGuard.RETURN_S` | 5 s | `presence.py` | Back this long → resume |
| `infer_width`, `detector_every` | 640, 2 | `focoos_backend.py` | Inference resolution, and run the detector every N frames |

The **Min confidence** slider under the video filters all other objects and the pose model at runtime.

---

## Project structure

```
coachcam/
├── app.py               PySide6 window: camera thread, video view, notification bar, timer, chat, themes
├── backend.py           Backend interface (process_frame / chat), rule-based command parser, mock backends
├── focoos_backend.py    Real backend: Focoos detection + pose, Gemma chat and photo check via Ollama
├── vision.py            Detection/Scene data, drawing, phone_in_hand(), head_ratio(), test scene
├── phone_monitor.py     Phone in hand → Gemma check → alert + repeat warnings (pure logic)
├── session.py           Posture calibration and slouch warnings, phone / slouch / away time (pure logic)
├── presence.py          Auto-pause when you leave, auto-resume when you return (pure logic)
├── pomodoro.py          Timer with history, independent of the UI
├── dialogs.py           History window and the clock-input parser
├── tests/               28 pytest tests, no camera, GPU or Ollama needed
├── docs/screenshots/    Images used in this README
├── run.bat              One-click setup and start on Windows
├── requirements.txt     UI and helper packages (Focoos is installed separately)
└── CLAUDE.md            Developer guide: architecture, contracts, Focoos facts, rules
```

The logic modules (`phone_monitor`, `session`, `presence`, `pomodoro`) take an injectable clock and have no Qt or
camera code, so the whole behaviour is tested with a fake clock in a couple of seconds.

## Running the tests

```powershell
.venv\Scripts\activate
python -m pytest -q
```

The tests use fake models and a small fake Ollama HTTP server, so they need no camera, GPU, model download or internet.

---

## Privacy

- **No camera frame is ever written to disk.**
- The photo for the phone check is cropped around you and the phone, kept in memory, and sent only to the **local**
  Ollama server.
- Nothing leaves the laptop. CoachCAM works with Wi-Fi off once the models are downloaded.
- Focus view hides the camera image completely.

## Troubleshooting

| Problem | Fix |
| --- | --- |
| Everything is slow, `torch.cuda.is_available()` is `False` | CPU-only torch. See the reinstall line under *Manual installation*. |
| `can't open file ... app.py` | You are in the wrong folder: `cd` into the project first. |
| Wrong Python is used (e.g. an Espressif or system Python) | Activate the venv with `.venv\Scripts\Activate.ps1` and check `where.exe python`. |
| Black video or "Camera 0 not available" | Pick another camera in the top bar or start with `--camera 1`. |
| Phone alerts say "camera heuristic" instead of "Gemma checked the camera" | Ollama is not running or the model is missing: start Ollama and run `ollama pull gemma4:e2b`. |
| First chat answer takes about 20 s | The model is loading. It stays loaded for 60 minutes afterwards. |
| Focus keeps hunting | Press **F**, hold still, press **L**. If the camera ignores focus commands, turn the lens by hand. |
| Running out of GPU memory | Check `ollama ps` (should say `100% GPU`) and `nvidia-smi`. Close other GPU apps. |

## Limitations and future work

- Thresholds are tuned on one person and one camera position, not on a user study.
- One user at a time: the largest person in view.
- Windows-first (`run.bat`, DirectShow camera backend). The Python code itself is cross-platform.
- **Desk-zone mask (planned):** a polygon mask applied with `cv2.bitwise_and`, so people walking by in the
  background never count as "present" or trigger alerts.
- Faster inference by exporting the Focoos models to ONNX/TensorRT.

## Team

- Gürkan Eren Turan
- Hicazi Yiğit Ölmez
- Kuzey Uysal ([@M-Kuzey-Uysal](https://github.com/M-Kuzey-Uysal))

## Acknowledgements

- [CaLLMe Champ](https://allai.events/event/callme-champ---the-hackathon-on-ai-in-small-spaces) organisers: IEEE-HKN Mu Nu Chapter and MALTO (Machine Learning @ PoliTo)
- [Focoos AI](https://github.com/FocoosAI/focoos) for the vision models and SDK
- [Ollama](https://ollama.com) and Google's Gemma models
