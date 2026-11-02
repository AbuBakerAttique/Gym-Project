# AI Gym Tracker — Rep Counter & Form Analyzer

A real-time pose estimation app that counts your exercise reps, checks your form from joint angles, and gives live feedback. Point your phone (or laptop webcam) at yourself, pick an exercise, and start training.

No paid APIs. Pose detection runs on-device with [MediaPipe](https://developers.google.com/mediapipe), and the rep counting and form rules are plain Python.

**Tech stack:** Python · Flask · MediaPipe (Python + MediaPipe.js) · OpenCV · NumPy · pyttsx3 · React + Vite

---

## Features

- **6 exercises:** bicep curl, squat, push-up, shoulder press, lunge, deadlift
- **Automatic rep and set counting** with an angle-threshold state machine (default 10 reps per set)
- **Form checks** for each exercise, e.g. *"Keep elbows in!"*, *"Straighten your back!"*, *"Go deeper!"*, *"Keep body in a straight line!"*
- **Form accuracy score:** the live percentage of frames with correct form (see [Form accuracy](#form-accuracy))
- **Phone camera mode:** scan a QR code and your phone becomes the camera. Pose detection runs in the phone's browser.
- **Voice feedback** (desktop mode) with a cooldown so it doesn't nag
- **Session summary + JSON log** saved to `sessions/` (desktop mode)
- **Cloud deployable** to Render with the included `render.yaml`

---

## How it works

```
 Phone browser                              Flask server (app.py)
 ┌──────────────────────────┐   landmarks   ┌──────────────────────────────┐
 │ Camera → MediaPipe.js    │ ────────────▶ │ PhoneSession                 │
 │ (33 body landmarks)      │  /api/landmarks│  ├─ angle_utils  (angles)   │
 │                          │ ◀──────────── │  ├─ rep_counter  (reps/sets) │
 │ Live stats + warnings    │     stats     │  └─ form_checker (form rules)│
 └──────────────────────────┘               └──────────────────────────────┘
```

1. MediaPipe finds 33 body landmarks in each frame.
2. `calculate_angle(a, b, c)` gets the joint angle at `b` (elbow, knee or hip).
3. The rep counter counts a rep when the tracked angle drops **below** a low threshold and then rises **above** a high threshold:

   | Exercise       | Tracked joint | Low → High |
   |----------------|---------------|------------|
   | Bicep curl     | Elbow         | 30° → 160° |
   | Squat          | Knee          | 90° → 160° |
   | Push-up        | Elbow         | 90° → 160° |
   | Shoulder press | Elbow         | 85° → 165° |
   | Lunge          | Knee          | 90° → 155° |
   | Deadlift       | Hip           | 75° → 160° |

4. The form checker applies the rules for each exercise (back angle, knee-over-foot drift, elbow flare, body line) and returns warnings.

### Form accuracy

Every frame where a person is detected gets marked as **good form** or **bad form**. The session's form accuracy is:

```
form accuracy (%) = good-form frames / total tracked frames × 100
```

- It starts at **100%** and updates live on the phone dashboard, the React dashboard and the OpenCV overlay.
- The session summary and the saved JSON log include the final accuracy (`form_accuracy_pct`), the number of frames analysed and your most common mistakes (e.g. *"Keep elbows in!" × 4*).
- Repeated warnings are only logged once until your form is good again, so one long mistake doesn't flood the mistakes list.

This number tells you how *consistently* you moved within the form rules. It isn't a measured accuracy of the pose model itself, and it depends on lighting, camera angle and how much of your body is in frame.

You can tune the thresholds in [Model/rep_counter.py](Model/rep_counter.py) and [Model/form_checker.py](Model/form_checker.py).

---

## Project structure

```
Gym-Project/
├── app.py                  # Flask server: phone dashboard, REST API, QR code, HTTPS
├── run_pose.py             # Launches the standalone desktop OpenCV tracker
├── Model/
│   ├── angle_utils.py      # Joint angle maths
│   ├── rep_counter.py      # Exercise enum + rep/set state machine
│   ├── form_checker.py     # Form rules for each exercise + accuracy tracking
│   ├── phone_session.py    # Processes landmarks sent from the phone
│   ├── workout_worker.py   # Background webcam + pose loop (MJPEG stream)
│   ├── pose_detector.py    # Standalone OpenCV app (voice, summary, JSON log)
│   ├── mp_utils.py         # MediaPipe setup (legacy Solutions or Tasks API)
│   ├── voice_feedback.py   # Non-blocking text-to-speech
│   ├── session_export.py   # Session summary screen + JSON export
│   └── ssl_utils.py        # Self-signed certificate for local HTTPS
├── frontend/               # React + Vite dashboard for webcam mode
├── requirements.txt        # Full local dependencies
├── requirements-cloud.txt  # Slim dependencies for Render (no mediapipe/opencv)
└── Procfile / render.yaml  # Deployment config
```

---

## Getting started

### Prerequisites

- Python 3.10+
- Node.js 18+ (only for the React dashboard)
- A webcam, or a phone on the same Wi-Fi network

### Install

```bash
git clone https://github.com/AbuBakerAttique/Gym-Project.git
cd Gym-Project

python3 -m venv .venv
source .venv/bin/activate      # Windows: .venv\Scripts\activate
pip install -r requirements.txt
```

> On first run, the MediaPipe Tasks API downloads a small pose model (~5 MB) to `~/.cache/gym-project/`.

---

## Usage

### 1. Phone camera mode (recommended)

```bash
python app.py
```

- The server starts on `https://<your-local-ip>:5001` and prints a QR code in the terminal (it's also served at `/qr.png`).
- Scan the QR code with your phone. **The phone and computer must be on the same Wi-Fi network.**
- The certificate is self-signed, so your phone will show a security warning:
  - **iOS:** tap *Show Details* → *visit this website*
  - **Android:** tap *Advanced* → *Proceed to site*
- Allow camera access, pick an exercise and start your set.

Browsers only allow camera access over HTTPS, so the app generates `server.crt` / `server.key` on first run. These files are git-ignored. Don't commit them.

### 2. Desktop OpenCV tracker

```bash
python run_pose.py
```

| Key | Action |
|-----|--------|
| `1` | Bicep curl |
| `2` | Squat |
| `3` | Push-up |
| `q` | End session (shows summary and saves JSON to `sessions/`) |

### 3. React dashboard (webcam mode)

With `app.py` running:

```bash
cd frontend
npm install
npm run dev
```

Open http://localhost:5173. The dashboard shows the annotated webcam stream (`/video_feed`) and live stats, and lets you start, stop and switch exercises.

---

## API

| Method | Endpoint              | Description |
|--------|-----------------------|-------------|
| `GET`  | `/`                   | Mobile dashboard (phone camera + MediaPipe.js) |
| `POST` | `/api/landmarks`      | Send `{ "landmarks": [{x, y, z, visibility}, …] }` and get back rep and form stats |
| `POST` | `/api/phone/exercise` | Set the phone session exercise: `{ "exercise": "squat" }` |
| `POST` | `/api/phone/reset`    | Reset the phone session |
| `GET`  | `/qr.png`             | QR code for the app URL |
| `GET`  | `/api/stats`          | Webcam-mode stats *(local only)* |
| `POST` | `/api/start`, `/api/stop` | Start/stop the webcam worker *(local only)* |
| `POST` | `/api/exercise`       | Set the webcam-mode exercise *(local only)* |
| `GET`  | `/video_feed`         | MJPEG stream of the annotated webcam *(local only)* |

Exercise values: `curl`, `squat`, `pushup`, `press` (shoulder press), `lunge`, `deadlift`.

---

## Deploying to Render

The repo is ready for [Render](https://render.com):

1. Push the repo to GitHub.
2. In Render, create a **Web Service** from the repo. It picks up `render.yaml` automatically.
   - Build: `pip install -r requirements-cloud.txt`
   - Start: `gunicorn app:app --bind 0.0.0.0:$PORT --workers 2 --threads 4 --timeout 120`
3. Open the `https://…onrender.com` URL on your phone.

In the cloud, pose detection runs entirely on the phone, so the server doesn't need MediaPipe or OpenCV. The webcam (`/api/stats`, `/video_feed`, …) endpoints are turned off automatically when the `RENDER` environment variable is set.

> On Render's free tier the app sleeps after 15 minutes without traffic, so the first request after that takes about 30 seconds.

---

## Troubleshooting

- **Phone can't reach the server:** check that both devices are on the same Wi-Fi and that your firewall allows port `5001`.
- **Camera doesn't start on the phone:** make sure the URL starts with `https://` and that you accepted the certificate warning.
- **No voice on desktop:** `pyttsx3` needs a system TTS engine (built in on macOS and Windows; on Linux, install `espeak`).
- **Reps not counting:** stand so your whole body (or at least the tracked joint) is in frame, side-on for curls, push-ups and deadlifts.
