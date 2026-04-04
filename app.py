"""
Flask server — HTTPS + phone camera mode + QR code.

LOCAL run:  python app.py
            Scan the QR printed in the terminal with your phone (same WiFi).

CLOUD run:  Deployed to Render — Render provides HTTPS automatically.
            Phone camera + MediaPipe.js works the same way.
            Mac-camera mode (WorkoutWorker) is disabled in cloud.

Phone flow:
  1. Scan QR → phone opens the app URL.
  2. Tap Allow when asked for camera access.
  3. MediaPipe.js runs pose detection on the PHONE's camera.
  4. Landmarks are sent to this server every frame.
  5. Server does rep counting + form checking and returns live stats.
"""

from __future__ import annotations

import io
import os
import socket
import time
from pathlib import Path

import qrcode
from flask import Flask, Response, jsonify, request, send_file
from flask_cors import CORS

from Model.phone_session import PhoneSession

# ── cloud detection ───────────────────────────────────────────────────────────
# Render automatically sets the RENDER env var when running in the cloud.
_CLOUD = bool(os.environ.get("RENDER"))

if not _CLOUD:
    from Model.ssl_utils import ensure_cert
    from Model.workout_worker import WorkoutWorker

# ── app setup ─────────────────────────────────────────────────────────────────
app = Flask(__name__)
CORS(app)

phone = PhoneSession()                   # Phone-camera mode (mobile dashboard)
worker = WorkoutWorker(use_voice=True) if not _CLOUD else None  # Mac-camera (local only)


# ── helpers ───────────────────────────────────────────────────────────────────

def get_local_ip() -> str:
    try:
        s = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
        s.connect(("8.8.8.8", 80))
        ip = s.getsockname()[0]
        s.close()
        return ip
    except Exception:
        return "127.0.0.1"


def get_app_url() -> str:
    """Return the public URL of this server (works locally and on Render)."""
    render_url = os.environ.get("RENDER_EXTERNAL_URL")  # set automatically by Render
    if render_url:
        return render_url.rstrip("/")
    port = int(os.environ.get("PORT", "5001"))
    return f"https://{get_local_ip()}:{port}"


def make_qr_png(url: str) -> bytes:
    img = qrcode.make(url)
    buf = io.BytesIO()
    img.save(buf, format="PNG")
    buf.seek(0)
    return buf.getvalue()


# ── MJPEG stream (Mac camera → local mode only) ───────────────────────────────

def _mjpeg_gen():
    boundary = b"frame"
    while True:
        jpg = worker.get_jpeg()
        if jpg:
            yield (
                b"--" + boundary
                + b"\r\nContent-Type: image/jpeg\r\n\r\n"
                + jpg + b"\r\n"
            )
        time.sleep(0.03)


@app.route("/video_feed")
def video_feed():
    if _CLOUD or worker is None:
        return jsonify({"error": "Mac-camera not available in cloud mode"}), 404
    return Response(_mjpeg_gen(), mimetype="multipart/x-mixed-replace; boundary=frame")


# ── QR code ───────────────────────────────────────────────────────────────────

@app.route("/qr.png")
def qr_png():
    url = get_app_url()
    return send_file(io.BytesIO(make_qr_png(url)), mimetype="image/png")


# ── Mac-camera REST API (local mode only) ────────────────────────────────────

@app.route("/api/stats")
def api_stats():
    if _CLOUD or worker is None:
        return jsonify({"error": "Not available in cloud mode"}), 404
    return jsonify(worker.snapshot_stats())


@app.route("/api/start", methods=["POST"])
def api_start():
    if _CLOUD or worker is None:
        return jsonify({"error": "Not available in cloud mode"}), 404
    worker.start()
    return jsonify({"ok": True})


@app.route("/api/stop", methods=["POST"])
def api_stop():
    if _CLOUD or worker is None:
        return jsonify({"error": "Not available in cloud mode"}), 404
    worker.stop()
    return jsonify({"ok": True})


@app.route("/api/exercise", methods=["POST"])
def api_exercise():
    if _CLOUD or worker is None:
        return jsonify({"error": "Not available in cloud mode"}), 404
    data = request.get_json(silent=True) or {}
    ex   = data.get("exercise", "curl")
    worker.set_exercise(str(ex))
    phone.set_exercise(str(ex))
    return jsonify({"ok": True, "exercise": worker.rep_counter.exercise.label})


# ── Phone-camera API ──────────────────────────────────────────────────────────

@app.route("/api/landmarks", methods=["POST"])
def api_landmarks():
    """
    Receive 33 MediaPipe landmarks from the phone browser and return stats.

    Body: { "landmarks": [ {"x":…,"y":…,"z":…,"visibility":…}, … ] }
    """
    data = request.get_json(silent=True) or {}
    raw  = data.get("landmarks", [])
    stats = phone.process(raw)
    return jsonify(stats)


@app.route("/api/phone/exercise", methods=["POST"])
def api_phone_exercise():
    data = request.get_json(silent=True) or {}
    phone.set_exercise(str(data.get("exercise", "curl")))
    return jsonify({"ok": True, "exercise": phone.rep_counter.exercise.label})


@app.route("/api/phone/reset", methods=["POST"])
def api_phone_reset():
    phone.reset()
    return jsonify({"ok": True})


# ── Mobile dashboard (phone camera + MediaPipe.js) ────────────────────────────

MOBILE_HTML = r"""<!DOCTYPE html>
<html lang="en">
<head>
  <meta charset="UTF-8">
  <meta name="viewport" content="width=device-width, initial-scale=1.0, maximum-scale=1.0, user-scalable=no">
  <title>AI Gym Tracker</title>
  <style>
    *, *::before, *::after { box-sizing: border-box; margin: 0; padding: 0; }

    body {
      background: #0a0a0a;
      color: #e8e8e8;
      font-family: -apple-system, BlinkMacSystemFont, 'Segoe UI', sans-serif;
      height: 100dvh;
      display: flex;
      flex-direction: column;
      overflow: hidden;
    }

    /* ── camera viewport ── */
    #cam-wrap {
      position: relative;
      flex: 1;
      background: #111;
      overflow: hidden;
    }
    #cam-video {
      position: absolute;
      inset: 0;
      width: 100%; height: 100%;
      object-fit: cover;
      /* mirror set dynamically by JS depending on front/back camera */
    }
    #cam-canvas {
      position: absolute;
      inset: 0;
      width: 100%; height: 100%;
      /* mirror set dynamically by JS depending on front/back camera */
    }

    /* ── loading overlay ── */
    #loading {
      position: absolute;
      inset: 0;
      display: flex;
      flex-direction: column;
      align-items: center;
      justify-content: center;
      background: rgba(0,0,0,0.85);
      z-index: 10;
      gap: 14px;
      text-align: center;
      padding: 24px;
    }
    #loading.hidden { display: none; }
    .spinner {
      width: 44px; height: 44px;
      border: 4px solid #1e1e1e;
      border-top-color: #00e5ff;
      border-radius: 50%;
      animation: spin 0.9s linear infinite;
    }
    @keyframes spin { to { transform: rotate(360deg); } }
    #load-text { color: #aaa; font-size: 0.85rem; line-height: 1.5; }

    /* ── stats overlay (top-left of camera) ── */
    #hud {
      position: absolute;
      top: 10px; left: 10px;
      background: rgba(10,10,10,0.78);
      border: 1px solid #222;
      border-radius: 10px;
      padding: 8px 12px;
      display: flex;
      gap: 18px;
      z-index: 5;
    }
    .hud-item { text-align: center; }
    .hud-val  { font-size: 1.5rem; font-weight: 700; color: #00e5ff; line-height: 1; }
    .hud-lbl  { font-size: 0.6rem; color: #666; text-transform: uppercase; letter-spacing: 0.05em; margin-top: 2px; }

    /* ── form banner (bottom of camera) ── */
    #form-banner {
      position: absolute;
      bottom: 0; left: 0; right: 0;
      padding: 6px 12px;
      font-size: 0.78rem;
      font-weight: 600;
      text-align: center;
      z-index: 5;
      transition: background 0.25s, color 0.25s;
    }
    #form-banner.good { background: rgba(0,80,0,0.75); color: #4cff72; }
    #form-banner.bad  { background: rgba(80,0,0,0.75); color: #ff6b6b; }

    /* ── camera setup popup ── */
    #setup-modal {
      display: none;
      position: fixed;
      inset: 0;
      background: rgba(0,0,0,0.82);
      z-index: 50;
      align-items: center;
      justify-content: center;
      padding: 20px;
    }
    #setup-modal.show { display: flex; }
    .setup-card {
      background: #161616;
      border: 1px solid #2a2a2a;
      border-radius: 18px;
      padding: 22px 20px 18px;
      max-width: 360px;
      width: 100%;
      text-align: center;
    }
    .setup-ex-name {
      font-size: 1rem;
      font-weight: 700;
      color: #00e5ff;
      text-transform: uppercase;
      letter-spacing: 0.08em;
      margin-bottom: 14px;
    }
    .setup-diagram {
      font-size: 2.8rem;
      line-height: 1;
      margin-bottom: 6px;
    }
    .setup-angle-label {
      font-size: 0.72rem;
      color: #555;
      margin-bottom: 16px;
      text-transform: uppercase;
      letter-spacing: 0.06em;
    }
    .setup-tips {
      list-style: none;
      text-align: left;
      display: flex;
      flex-direction: column;
      gap: 9px;
      margin-bottom: 20px;
    }
    .setup-tips li {
      display: flex;
      align-items: flex-start;
      gap: 9px;
      font-size: 0.82rem;
      color: #ccc;
      line-height: 1.4;
    }
    .setup-tips li span.ico {
      font-size: 1rem;
      flex-shrink: 0;
      margin-top: 1px;
    }
    #btn-got-it {
      width: 100%;
      padding: 13px;
      border-radius: 12px;
      border: none;
      background: #00e5ff;
      color: #000;
      font-size: 0.95rem;
      font-weight: 700;
      cursor: pointer;
      letter-spacing: 0.04em;
    }
    #btn-show-form-guide {
      width: 100%;
      padding: 10px;
      border-radius: 10px;
      border: 1.5px solid #2a2a2a;
      background: transparent;
      color: #aaa;
      font-size: 0.82rem;
      font-weight: 600;
      cursor: pointer;
      margin-top: 8px;
    }

    /* ── form guide modal ── */
    #form-guide-modal {
      display: none;
      position: fixed;
      inset: 0;
      background: rgba(0,0,0,0.92);
      z-index: 60;
      overflow-y: auto;
      padding: 16px;
    }
    #form-guide-modal.show { display: block; }
    .fg-card {
      background: #161616;
      border: 1px solid #2a2a2a;
      border-radius: 18px;
      padding: 20px 18px 22px;
      max-width: 420px;
      margin: 0 auto;
    }
    .fg-top {
      display: flex;
      align-items: center;
      justify-content: space-between;
      margin-bottom: 16px;
    }
    .fg-title {
      font-size: 1rem;
      font-weight: 700;
      color: #00e5ff;
      text-transform: uppercase;
      letter-spacing: 0.07em;
    }
    #btn-fg-close {
      background: #222;
      border: none;
      color: #888;
      font-size: 1rem;
      border-radius: 50%;
      width: 30px; height: 30px;
      cursor: pointer;
      display: flex; align-items: center; justify-content: center;
    }

    /* 3D pose viewer */
    .fg-3d-wrap {
      position: relative;
      width: 100%;
      height: 230px;
      background: #080808;
      border-radius: 12px;
      overflow: hidden;
      margin-bottom: 18px;
      touch-action: none;
    }
    #pose-3d-canvas {
      width: 100%;
      height: 100%;
      display: block;
    }
    .fg-3d-phase {
      position: absolute;
      top: 8px; left: 50%;
      transform: translateX(-50%);
      font-size: 0.65rem;
      font-weight: 700;
      color: #00e5ff;
      text-transform: uppercase;
      letter-spacing: 0.1em;
      background: rgba(0,0,0,0.7);
      padding: 3px 12px;
      border-radius: 20px;
      pointer-events: none;
    }
    .fg-3d-hint {
      position: absolute;
      bottom: 7px; right: 10px;
      font-size: 0.58rem;
      color: #333;
      pointer-events: none;
    }

    /* sections */
    .fg-section-label {
      font-size: 0.65rem;
      font-weight: 700;
      color: #00e5ff;
      text-transform: uppercase;
      letter-spacing: 0.1em;
      margin-bottom: 8px;
      margin-top: 16px;
    }
    .fg-steps {
      list-style: none;
      display: flex;
      flex-direction: column;
      gap: 8px;
    }
    .fg-steps li {
      display: flex;
      gap: 10px;
      font-size: 0.82rem;
      color: #ccc;
      line-height: 1.45;
    }
    .fg-step-num {
      background: #00e5ff;
      color: #000;
      font-weight: 700;
      font-size: 0.65rem;
      border-radius: 50%;
      width: 20px; height: 20px;
      display: flex; align-items: center; justify-content: center;
      flex-shrink: 0;
      margin-top: 1px;
    }
    .fg-mistakes {
      list-style: none;
      display: flex;
      flex-direction: column;
      gap: 7px;
    }
    .fg-mistakes li {
      display: flex;
      gap: 9px;
      font-size: 0.8rem;
      color: #ccc;
      line-height: 1.4;
    }
    .fg-cam-box {
      background: #0e0e0e;
      border: 1px solid #1e1e1e;
      border-radius: 10px;
      padding: 10px 12px;
      margin-top: 16px;
      display: flex;
      gap: 10px;
      align-items: flex-start;
      font-size: 0.78rem;
      color: #888;
      line-height: 1.4;
    }
    .fg-cam-box .cam-ico { font-size: 1.2rem; flex-shrink: 0; }
    #btn-fg-done {
      width: 100%;
      padding: 13px;
      border-radius: 12px;
      border: none;
      background: #00e5ff;
      color: #000;
      font-size: 0.95rem;
      font-weight: 700;
      cursor: pointer;
      margin-top: 20px;
    }

    /* ── bottom controls ── */
    #controls {
      background: #111;
      border-top: 1px solid #1e1e1e;
      padding: 10px 12px 14px;
      display: flex;
      flex-direction: column;
      gap: 8px;
    }

    /* exercise row — scrollable so all 6 fit on any screen width */
    .ex-row {
      display: flex;
      gap: 7px;
      overflow-x: auto;
      padding-bottom: 2px;
      scrollbar-width: none;
    }
    .ex-row::-webkit-scrollbar { display: none; }
    .ex-btn {
      flex: 0 0 auto;
      min-width: 68px;
      padding: 8px 10px;
      border-radius: 8px;
      border: 1.5px solid #2a2a2a;
      background: #1a1a1a;
      color: #888;
      font-size: 0.68rem;
      font-weight: 600;
      cursor: pointer;
      text-transform: uppercase;
      letter-spacing: 0.03em;
      white-space: nowrap;
      text-align: center;
    }
    .ex-btn.active { border-color: #00e5ff; background: #002b33; color: #00e5ff; }

    /* action row */
    .action-row {
      display: flex;
      gap: 8px;
    }
    .action-btn {
      flex: 1;
      padding: 11px;
      border-radius: 10px;
      border: none;
      font-size: 0.9rem;
      font-weight: 700;
      cursor: pointer;
      letter-spacing: 0.04em;
    }
    #btn-cam   { background: #00b0cc; color: #000; }
    #btn-flip  { background: #2a2a2a; color: #ccc; flex: 0 0 48px; font-size: 1.2rem; }
    #btn-reset { background: #2a2a2a; color: #aaa; }

    /* phase hint */
    #phase-hint {
      text-align: center;
      font-size: 0.7rem;
      color: #555;
      min-height: 1em;
    }
  </style>
</head>
<body>

<!-- Camera + Canvas -->
<div id="cam-wrap">
  <video id="cam-video" playsinline autoplay muted></video>
  <canvas id="cam-canvas"></canvas>

  <!-- Loading overlay -->
  <div id="loading">
    <div class="spinner"></div>
    <div id="load-text">Loading AI model…<br><small>First load may take 10–20 s on slow WiFi</small></div>
  </div>

  <!-- Stats HUD -->
  <div id="hud">
    <div class="hud-item">
      <div class="hud-val" id="h-reps">0</div>
      <div class="hud-lbl">Reps</div>
    </div>
    <div class="hud-item">
      <div class="hud-val" id="h-set">1</div>
      <div class="hud-lbl">Set</div>
    </div>
    <div class="hud-item">
      <div class="hud-val" id="h-acc">—</div>
      <div class="hud-lbl">Form %</div>
    </div>
  </div>

  <!-- Form feedback -->
  <div id="form-banner" class="good">Waiting for pose…</div>
</div>

<!-- Camera Setup Popup -->
<div id="setup-modal">
  <div class="setup-card">
    <div class="setup-ex-name" id="setup-ex-name">Bicep Curl</div>
    <div class="setup-diagram" id="setup-diagram">📱➡️🧍</div>
    <div class="setup-angle-label" id="setup-angle-label">Side view</div>
    <ul class="setup-tips" id="setup-tips"></ul>
    <button id="btn-got-it">Got it — Let's go! 💪</button>
    <button id="btn-show-form-guide">📋 How to do this exercise?</button>
  </div>
</div>

<!-- Form Guide Modal -->
<div id="form-guide-modal">
  <div class="fg-card">
    <div class="fg-top">
      <div class="fg-title" id="fg-title">Bicep Curl</div>
      <button id="btn-fg-close">✕</button>
    </div>

    <!-- 3D animated pose viewer -->
    <div class="fg-3d-wrap" id="fg-3d-wrap">
      <canvas id="pose-3d-canvas"></canvas>
      <div class="fg-3d-phase" id="fg-3d-phase">Start</div>
      <div class="fg-3d-hint">Drag to rotate</div>
    </div>

    <!-- Steps -->
    <div class="fg-section-label">How to do it</div>
    <ul class="fg-steps" id="fg-steps"></ul>

    <!-- Mistakes -->
    <div class="fg-section-label">❌ Common mistakes</div>
    <ul class="fg-mistakes" id="fg-mistakes"></ul>

    <!-- Camera reminder -->
    <div class="fg-cam-box">
      <span class="cam-ico">📱</span>
      <span id="fg-cam-tip"></span>
    </div>

    <button id="btn-fg-done">Got it — Let's go! 💪</button>
  </div>
</div>

<!-- Bottom controls -->
<div id="controls">
  <div class="ex-row">
    <button class="ex-btn active" data-ex="curl">Bicep Curl</button>
    <button class="ex-btn" data-ex="squat">Squat</button>
    <button class="ex-btn" data-ex="pushup">Push-up</button>
    <button class="ex-btn" data-ex="shoulder_press">Shoulder Press</button>
    <button class="ex-btn" data-ex="lunge">Lunge</button>
    <button class="ex-btn" data-ex="deadlift">Deadlift</button>
  </div>
  <div class="action-row">
    <button class="action-btn" id="btn-cam">📷 Start Camera</button>
    <button class="action-btn" id="btn-flip" title="Flip camera">🔄</button>
    <button class="action-btn" id="btn-reset">↺ Reset</button>
  </div>
  <div id="phase-hint"></div>
</div>

<script src="https://cdnjs.cloudflare.com/ajax/libs/three.js/r128/three.min.js"></script>
<script type="module">
// ── MediaPipe Tasks Vision (CDN) ──────────────────────────────────────────────
import {
  PoseLandmarker,
  FilesetResolver,
  DrawingUtils,
} from "https://cdn.jsdelivr.net/npm/@mediapipe/tasks-vision@0.10.14/vision_bundle.mjs";

const MODEL_URL =
  "https://storage.googleapis.com/mediapipe-models/pose_landmarker/" +
  "pose_landmarker_lite/float16/latest/pose_landmarker_lite.task";

// Skeleton connections (same as Python)
const CONNECTIONS = [
  [11,12],[11,23],[12,24],[23,24],
  [11,13],[13,15],[12,14],[14,16],
  [23,25],[25,27],[24,26],[26,28],
];

// ── DOM refs ──────────────────────────────────────────────────────────────────
const video     = document.getElementById("cam-video");
const canvas    = document.getElementById("cam-canvas");
const ctx       = canvas.getContext("2d");
const loading   = document.getElementById("loading");
const loadText  = document.getElementById("load-text");
const banner    = document.getElementById("form-banner");
const phaseHint = document.getElementById("phase-hint");
const hReps     = document.getElementById("h-reps");
const hSet      = document.getElementById("h-set");
const hAcc      = document.getElementById("h-acc");
const btnCam    = document.getElementById("btn-cam");
const btnReset  = document.getElementById("btn-reset");

// ── state ─────────────────────────────────────────────────────────────────────
let poseLandmarker  = null;
let cameraRunning   = false;
let sendBusy        = false;
let formOk          = true;
let lastTs          = 0;
let facingMode      = "environment";   // default = back camera

// voice state
let lastRepCount    = 0;
let lastWarnText    = "";
let lastWarnAt      = 0;
const WARN_COOLDOWN = 4000;   // ms — don't repeat same warning more than once per 4 s
let goodFormStreak  = 0;      // frames with good form in a row

// ── voice (Web Speech API — built into every modern mobile browser) ────────────
function speak(text) {
  if (!window.speechSynthesis) return;
  // Cancel anything currently being spoken so new message cuts in immediately
  window.speechSynthesis.cancel();
  const utt = new SpeechSynthesisUtterance(text);
  utt.rate   = 1.1;   // slightly faster — feels more natural for gym feedback
  utt.pitch  = 1.0;
  utt.volume = 1.0;
  window.speechSynthesis.speak(utt);
}

// ── init MediaPipe ────────────────────────────────────────────────────────────
async function initModel() {
  loadText.textContent = "Loading AI model… (first load: ~10–20 s)";
  const vision = await FilesetResolver.forVisionTasks(
    "https://cdn.jsdelivr.net/npm/@mediapipe/tasks-vision@0.10.14/wasm"
  );
  poseLandmarker = await PoseLandmarker.createFromOptions(vision, {
    baseOptions: { modelAssetPath: MODEL_URL, delegate: "GPU" },
    runningMode:                  "VIDEO",
    numPoses:                     1,
    minPoseDetectionConfidence:   0.5,
    minPosePresenceConfidence:    0.5,
    minTrackingConfidence:        0.5,
  });
  loading.classList.add("hidden");
}

// ── camera ────────────────────────────────────────────────────────────────────
function applyMirror() {
  // Front camera = mirror so it feels natural.
  // Back camera  = no mirror (you're filming yourself from behind/side).
  const mirror = facingMode === "user" ? "scaleX(-1)" : "none";
  video.style.transform  = mirror;
  canvas.style.transform = mirror;
}

async function startCamera() {
  try {
    const stream = await navigator.mediaDevices.getUserMedia({
      video: { facingMode, width: { ideal: 640 }, height: { ideal: 480 } },
      audio: false,
    });
    video.srcObject = stream;
    await new Promise(res => video.onloadedmetadata = res);
    await video.play();
    applyMirror();
    cameraRunning = true;
    btnCam.textContent = "⏹ Stop Camera";
    requestAnimationFrame(detect);
  } catch (err) {
    alert("Camera access denied or unavailable.\n\n" + err.message);
  }
}

function stopCamera() {
  if (video.srcObject) {
    video.srcObject.getTracks().forEach(t => t.stop());
    video.srcObject = null;
  }
  cameraRunning = false;
  btnCam.textContent = "📷 Start Camera";
  ctx.clearRect(0, 0, canvas.width, canvas.height);
}

// ── detection loop ────────────────────────────────────────────────────────────
function detect() {
  if (!cameraRunning) return;

  // Keep canvas in sync with video display size
  if (canvas.width !== video.videoWidth || canvas.height !== video.videoHeight) {
    canvas.width  = video.videoWidth  || 640;
    canvas.height = video.videoHeight || 480;
  }

  const now = performance.now();
  if (poseLandmarker && video.readyState >= 2 && now - lastTs > 50) {
    lastTs = now;
    const result = poseLandmarker.detectForVideo(video, now);
    ctx.clearRect(0, 0, canvas.width, canvas.height);

    if (result.landmarks && result.landmarks.length > 0) {
      const lms = result.landmarks[0];
      drawSkeleton(lms);
      sendLandmarks(lms);
    } else {
      banner.className   = "good";
      banner.textContent = "Stand back so your full body is visible";
    }
  }

  requestAnimationFrame(detect);
}

// ── skeleton drawing ──────────────────────────────────────────────────────────
function drawSkeleton(lms) {
  const W = canvas.width, H = canvas.height;
  const color = formOk ? "#00ff55" : "#ff4444";

  ctx.lineWidth   = 3;
  ctx.strokeStyle = color;
  for (const [a, b] of CONNECTIONS) {
    if (!lms[a] || !lms[b]) continue;
    ctx.beginPath();
    ctx.moveTo(lms[a].x * W, lms[a].y * H);
    ctx.lineTo(lms[b].x * W, lms[b].y * H);
    ctx.stroke();
  }

  ctx.fillStyle = color;
  for (let i = 11; i < lms.length; i++) {
    const lm = lms[i];
    if (!lm) continue;
    ctx.beginPath();
    ctx.arc(lm.x * W, lm.y * H, i >= 11 && i <= 28 ? 6 : 3, 0, 2 * Math.PI);
    ctx.fill();
  }
}

// ── send landmarks to server ──────────────────────────────────────────────────
async function sendLandmarks(lms) {
  if (sendBusy) return;
  sendBusy = true;
  try {
    const res  = await fetch("/api/landmarks", {
      method:  "POST",
      headers: { "Content-Type": "application/json" },
      body:    JSON.stringify({ landmarks: lms }),
    });
    const data = await res.json();
    updateHUD(data);
  } catch (_) {
    // server temporarily unreachable — ignore
  } finally {
    sendBusy = false;
  }
}

// ── update UI from server stats ───────────────────────────────────────────────
function updateHUD(d) {
  const newReps = d.total_reps ?? 0;
  hReps.textContent     = newReps;
  hSet.textContent      = `${d.set_number ?? 1}·${d.reps_in_set ?? 0}`;
  hAcc.textContent      = d.form_frames > 0 ? `${d.form_accuracy}%` : "—";
  phaseHint.textContent = d.phase_hint ?? "";

  // ── voice: rep count ──────────────────────────────────────────────────────
  if (newReps > lastRepCount) {
    // Say the number, e.g. "1", "2", … "10"
    speak(String(newReps));
    lastRepCount = newReps;
    goodFormStreak = 0;
  }

  // ── voice: form warnings ──────────────────────────────────────────────────
  formOk = d.form_ok !== false;
  if (formOk) {
    banner.className   = "good";
    banner.textContent = "✓ Good form";

    // Praise after 90 consecutive good-form frames (~4-5 s of clean reps)
    goodFormStreak++;
    if (goodFormStreak === 90) {
      speak("Good form, keep going!");
    }
  } else {
    goodFormStreak = 0;
    const warnings = d.warnings || [];
    const w        = warnings.join(" · ");
    banner.className   = "bad";
    banner.textContent = w || "Check your form";

    // Speak the first warning — but not more than once every 4 s
    const topWarn = warnings[0] || "";
    const now     = Date.now();
    if (topWarn && (topWarn !== lastWarnText || now - lastWarnAt > WARN_COOLDOWN)) {
      speak(topWarn);
      lastWarnText = topWarn;
      lastWarnAt   = now;
    }
  }
}

// ── form guide data (fully offline — no internet needed) ─────────────────────
const FORM_GUIDE = {
  curl: {
    name: "Bicep Curl",
    positions: [
      { emoji: "🧍", label: "Arms down" },
      { emoji: "💪", label: "Curl up" },
      { emoji: "🧍", label: "Lower slow" },
    ],
    steps: [
      "Stand tall, feet shoulder-width apart, core tight.",
      "Hold the weight with palms facing forward, arms fully extended at your sides.",
      "Keeping your ELBOWS pinned to your sides (don't let them drift forward), curl the weight up toward your shoulder.",
      "Squeeze your bicep hard at the top for 1 second.",
      "Lower the weight slowly — take 2–3 seconds going down. This is where the muscle grows.",
      "Repeat without swinging your back or shoulders.",
    ],
    mistakes: [
      { ico: "❌", text: "Swinging your body back to lift — use lighter weight instead." },
      { ico: "❌", text: "Elbows moving forward — they must stay locked at your sides." },
      { ico: "❌", text: "Dropping the weight fast on the way down — control it!" },
      { ico: "❌", text: "Wrists bending backward — keep them straight and firm." },
    ],
    camTip: "Side view, phone at waist height, 1.5–2 m away. Your elbow angle is invisible from the front.",
  },

  squat: {
    name: "Squat",
    positions: [
      { emoji: "🧍", label: "Stand tall" },
      { emoji: "🦵", label: "Sit deep" },
      { emoji: "🧍", label: "Drive up" },
    ],
    steps: [
      "Stand with feet slightly wider than shoulder-width. Toes pointed out 15–30°.",
      "Keep your chest up, core braced, and look straight ahead throughout.",
      "Push your knees out in the direction of your toes as you sit back and DOWN — like sitting into a chair behind you.",
      "Aim for thighs parallel to the floor or lower. The deeper, the better.",
      "Drive through your whole foot (not just toes) to stand back up.",
      "Lock out hips at the top. That's 1 rep.",
    ],
    mistakes: [
      { ico: "❌", text: "Knees caving inward — actively push them out throughout the squat." },
      { ico: "❌", text: "Heels lifting off the floor — improve ankle mobility or use heel elevation." },
      { ico: "❌", text: "Back rounding at the bottom — keep your chest proud and brace your core." },
      { ico: "❌", text: "Half reps — go deep enough so thighs are at least parallel." },
    ],
    camTip: "Side view, phone at knee-to-hip height, 2–3 m away. Full body (head to feet) must be in frame.",
  },

  pushup: {
    name: "Push-up",
    positions: [
      { emoji: "🤸", label: "Plank" },
      { emoji: "⬇️", label: "Lower" },
      { emoji: "🤸", label: "Press up" },
    ],
    steps: [
      "Start in a high plank: hands just wider than shoulder-width, fingers pointing forward.",
      "Body must form a perfectly straight line — head, hips, heels aligned. Squeeze your glutes and abs.",
      "Lower your chest toward the floor by bending your elbows. Keep them at about 45° from your body (not flared out wide).",
      "Chest should lightly touch or come very close to the floor.",
      "Press back up powerfully to the starting position.",
      "Don't let your hips sag or pike upward at any point.",
    ],
    mistakes: [
      { ico: "❌", text: "Sagging hips — your body should be a rigid plank, not a hammock." },
      { ico: "❌", text: "Flaring elbows out to 90° — keep them closer to 45° from your torso." },
      { ico: "❌", text: "Not going full depth — chest must nearly touch the floor each rep." },
      { ico: "❌", text: "Looking up too high — keep your neck neutral, eyes slightly forward." },
    ],
    camTip: "Side view, phone on the floor or very low surface, 1.5–2 m away. Your whole body (head to feet) must fit horizontally.",
  },

  shoulder_press: {
    name: "Shoulder Press",
    positions: [
      { emoji: "🙆", label: "At shoulders" },
      { emoji: "⬆️", label: "Press up" },
      { emoji: "🙆", label: "Lower slow" },
    ],
    steps: [
      "Stand or sit with weights at shoulder height, palms facing forward.",
      "Elbows should be at roughly 90° and slightly in front of your body — not behind your ears.",
      "Brace your core and AVOID arching your lower back — tuck your pelvis slightly.",
      "Press the weights directly overhead until arms are fully extended. Keep the path straight, not in front of you.",
      "At the top, weights should be directly above your shoulders (not in front).",
      "Lower slowly back to shoulder height — take 2 seconds down.",
    ],
    mistakes: [
      { ico: "❌", text: "Arching lower back — this compresses your spine. Tighten your abs before pressing." },
      { ico: "❌", text: "Pressing forward instead of straight up — keep the bar/dumbbells over your head." },
      { ico: "❌", text: "Flaring elbows too wide at the start — they should be slightly in front of the bar." },
      { ico: "❌", text: "Rushing the lowering phase — control the descent for better shoulder development." },
    ],
    camTip: "Side view, phone at chest height, 2–2.5 m away. Leave space above your head in frame — arms go fully overhead.",
  },

  lunge: {
    name: "Lunge",
    positions: [
      { emoji: "🧍", label: "Stand tall" },
      { emoji: "🚶", label: "Step & drop" },
      { emoji: "🧍", label: "Push back" },
    ],
    steps: [
      "Stand tall with feet hip-width apart, core braced, chest up.",
      "Take a long step forward with one foot. The longer the step, the better the stretch.",
      "Lower your back knee toward the floor — it should nearly touch but not slam down.",
      "Your front shin should be vertical (knee directly above ankle, not past toes).",
      "Keep your torso upright — don't lean forward.",
      "Push through your front heel to return to standing. That's 1 rep. Alternate legs.",
    ],
    mistakes: [
      { ico: "❌", text: "Front knee shooting past your toes — take a longer step." },
      { ico: "❌", text: "Leaning your torso forward — stand tall and use your core to balance." },
      { ico: "❌", text: "Steps too short — your back knee won't get low enough for a full rep." },
      { ico: "❌", text: "Letting back knee slam the floor — lower it with control." },
    ],
    camTip: "Side view, phone at knee level, 2–3 m away. IMPORTANT: step forward/backward, never toward the camera.",
  },

  deadlift: {
    name: "Deadlift",
    positions: [
      { emoji: "🏋️", label: "Hip hinge" },
      { emoji: "⬇️", label: "Lower bar" },
      { emoji: "🧍", label: "Stand tall" },
    ],
    steps: [
      "Stand with feet hip-width apart, bar over your mid-foot (if using barbell).",
      "Push your hips BACK (not down) to hinge forward. Think: 'close a drawer with your butt.'",
      "Keep your back flat and neutral — not rounded, not hyperextended. Chest proud.",
      "Grip the bar just outside your legs. Keep arms straight, bar close to your shins as you lift.",
      "Drive through your heels and PUSH THE FLOOR AWAY to stand up. Hips and shoulders rise together.",
      "Lock out hips fully at the top — squeeze glutes. Don't hyperextend your back.",
    ],
    mistakes: [
      { ico: "❌", text: "Rounding your lower back — the most common and dangerous mistake. Stop and reset." },
      { ico: "❌", text: "Bar drifting away from body — keep it dragging close to your legs throughout." },
      { ico: "❌", text: "Squatting the deadlift — this is a hip hinge, not a squat. Hips go back first." },
      { ico: "❌", text: "Jerking the weight — pull the slack out of the bar first, then lift smoothly." },
    ],
    camTip: "⚠️ Side view is ESSENTIAL for deadlift — back angle is invisible from the front. Phone at hip height, 2–2.5 m away.",
  },
};

// ── Three.js 3D Pose Viewer ────────────────────────────────────────────────────
const JKEYS = ['head','neck','lSho','rSho','lElb','rElb','lWri','rWri',
               'lHip','rHip','lKne','rKne','lAnk','rAnk'];

const SKEL = [
  ['head','neck'],
  ['neck','lSho'],['neck','rSho'],
  ['lSho','lElb'],['lElb','lWri'],
  ['rSho','rElb'],['rElb','rWri'],
  ['lSho','lHip'],['rSho','rHip'],
  ['lHip','rHip'],
  ['lHip','lKne'],['lKne','lAnk'],
  ['rHip','rKne'],['rKne','rAnk'],
];

// Pose library — each pose is {joint: [x,y,z], …}
const P = {
  stand: {
    head:[0,1.75,0], neck:[0,1.55,0],
    lSho:[-0.28,1.45,0], rSho:[0.28,1.45,0],
    lElb:[-0.45,1.05,0], rElb:[0.45,1.05,0],
    lWri:[-0.45,0.65,0], rWri:[0.45,0.65,0],
    lHip:[-0.18,0.88,0], rHip:[0.18,0.88,0],
    lKne:[-0.18,0.48,0], rKne:[0.18,0.48,0],
    lAnk:[-0.18,0.08,0], rAnk:[0.18,0.08,0],
  },
  curlUp: {
    head:[0,1.75,0], neck:[0,1.55,0],
    lSho:[-0.28,1.45,0], rSho:[0.28,1.45,0],
    lElb:[-0.28,1.22,0.08], rElb:[0.28,1.22,0.08],
    lWri:[-0.26,1.52,0.28], rWri:[0.26,1.52,0.28],
    lHip:[-0.18,0.88,0], rHip:[0.18,0.88,0],
    lKne:[-0.18,0.48,0], rKne:[0.18,0.48,0],
    lAnk:[-0.18,0.08,0], rAnk:[0.18,0.08,0],
  },
  squatDown: {
    head:[0,1.05,0.12], neck:[0,0.90,0.10],
    lSho:[-0.30,0.82,0.08], rSho:[0.30,0.82,0.08],
    lElb:[-0.52,0.60,0.12], rElb:[0.52,0.60,0.12],
    lWri:[-0.52,0.30,0.14], rWri:[0.52,0.30,0.14],
    lHip:[-0.28,0.50,0.06], rHip:[0.28,0.50,0.06],
    lKne:[-0.40,0.28,0.22], rKne:[0.40,0.28,0.22],
    lAnk:[-0.28,0.08,0],    rAnk:[0.28,0.08,0],
  },
  plankHigh: {
    head:[0.88,0.54,0], neck:[0.70,0.48,0],
    lSho:[0.52,0.44,-0.22], rSho:[0.52,0.44,0.22],
    lElb:[0.16,0.44,-0.26], rElb:[0.16,0.44,0.26],
    lWri:[-0.12,0.12,-0.26], rWri:[-0.12,0.12,0.26],
    lHip:[-0.18,0.36,-0.10], rHip:[-0.18,0.36,0.10],
    lKne:[-0.52,0.26,-0.10], rKne:[-0.52,0.26,0.10],
    lAnk:[-0.84,0.16,-0.10], rAnk:[-0.84,0.16,0.10],
  },
  plankLow: {
    head:[0.85,0.30,0], neck:[0.67,0.26,0],
    lSho:[0.50,0.22,-0.24], rSho:[0.50,0.22,0.24],
    lElb:[0.12,0.30,-0.28], rElb:[0.12,0.30,0.28],
    lWri:[-0.14,0.10,-0.26], rWri:[-0.14,0.10,0.26],
    lHip:[-0.20,0.20,-0.10], rHip:[-0.20,0.20,0.10],
    lKne:[-0.54,0.14,-0.10], rKne:[-0.54,0.14,0.10],
    lAnk:[-0.84,0.10,-0.10], rAnk:[-0.84,0.10,0.10],
  },
  pressStart: {
    head:[0,1.75,0], neck:[0,1.55,0],
    lSho:[-0.28,1.45,0], rSho:[0.28,1.45,0],
    lElb:[-0.44,1.46,0.16], rElb:[0.44,1.46,0.16],
    lWri:[-0.36,1.56,0.16], rWri:[0.36,1.56,0.16],
    lHip:[-0.18,0.88,0], rHip:[0.18,0.88,0],
    lKne:[-0.18,0.48,0], rKne:[0.18,0.48,0],
    lAnk:[-0.18,0.08,0], rAnk:[0.18,0.08,0],
  },
  pressUp: {
    head:[0,1.75,0], neck:[0,1.55,0],
    lSho:[-0.28,1.45,0], rSho:[0.28,1.45,0],
    lElb:[-0.28,1.68,0],   rElb:[0.28,1.68,0],
    lWri:[-0.22,1.96,0],   rWri:[0.22,1.96,0],
    lHip:[-0.18,0.88,0], rHip:[0.18,0.88,0],
    lKne:[-0.18,0.48,0], rKne:[0.18,0.48,0],
    lAnk:[-0.18,0.08,0], rAnk:[0.18,0.08,0],
  },
  lungeDown: {
    head:[0.04,1.70,0], neck:[0.04,1.50,0],
    lSho:[-0.24,1.40,0], rSho:[0.32,1.40,0],
    lElb:[-0.40,1.04,0], rElb:[0.48,1.04,0],
    lWri:[-0.40,0.66,0], rWri:[0.48,0.66,0],
    lHip:[-0.06,0.84,0.08], rHip:[0.22,0.84,0.0],
    lKne:[0.02,0.50,0.42],  rKne:[0.14,0.34,-0.24],
    lAnk:[0.02,0.08,0.68],  rAnk:[0.16,0.08,-0.48],
  },
  dlHinge: {
    head:[0.30,1.30,0], neck:[0.14,1.12,0],
    lSho:[-0.16,1.00,0], rSho:[0.22,1.00,0],
    lElb:[-0.32,0.80,0], rElb:[0.36,0.80,0],
    lWri:[-0.30,0.54,0], rWri:[0.34,0.54,0],
    lHip:[-0.18,0.82,0], rHip:[0.18,0.82,0],
    lKne:[-0.18,0.44,0.10], rKne:[0.18,0.44,0.10],
    lAnk:[-0.18,0.08,0], rAnk:[0.18,0.08,0],
  },
};

// Map exercise key → [startPose, endPose, phaseLabelStart, phaseLabelEnd, camDist, lookY]
const POSE_ANIM = {
  curl:           [P.stand,     P.curlUp,    'Arms down',   'Curl up!',       2.8, 1.0],
  squat:          [P.stand,     P.squatDown, 'Stand tall',  'Sit deep!',      3.2, 1.0],
  pushup:         [P.plankHigh, P.plankLow,  'Plank',       'Lower chest!',   3.0, 0.3],
  shoulder_press: [P.pressStart,P.pressUp,   'At shoulders','Press overhead!',3.2, 1.1],
  lunge:          [P.stand,     P.lungeDown, 'Stand tall',  'Lunge down!',    3.2, 0.9],
  deadlift:       [P.stand,     P.dlHinge,   'Stand tall',  'Hinge down!',    3.0, 0.9],
};

// Three.js globals
let _three = null; // {renderer, scene, camera, joints, limbs, animId, drag}

function _buildThree(canvas) {
  const W = canvas.clientWidth  || 360;
  const H = canvas.clientHeight || 230;
  canvas.width  = W;
  canvas.height = H;

  const renderer = new THREE.WebGLRenderer({ canvas, antialias: true, alpha: true });
  renderer.setSize(W, H);
  renderer.setPixelRatio(Math.min(window.devicePixelRatio, 2));
  renderer.setClearColor(0x080808, 1);

  const scene = new THREE.Scene();

  // Lighting
  scene.add(new THREE.AmbientLight(0xffffff, 0.6));
  const dir = new THREE.DirectionalLight(0xffffff, 1.4);
  dir.position.set(2, 4, 3);
  scene.add(dir);
  const dir2 = new THREE.DirectionalLight(0x4488ff, 0.4);
  dir2.position.set(-2, 1, -2);
  scene.add(dir2);

  // Floor grid
  const grid = new THREE.GridHelper(3, 10, 0x1a1a1a, 0x1a1a1a);
  grid.position.y = 0.01;
  scene.add(grid);

  const camera = new THREE.PerspectiveCamera(42, W / H, 0.1, 50);

  // Materials
  const jMat  = new THREE.MeshPhongMaterial({ color: 0x00e5ff, shininess: 80 });
  const hMat  = new THREE.MeshPhongMaterial({ color: 0xffd700, shininess: 80 });  // head
  const lMat  = new THREE.MeshPhongMaterial({ color: 0x00b0cc, shininess: 60 });

  // Build joints
  const joints = {};
  JKEYS.forEach(k => {
    const mat  = k === 'head' ? hMat : jMat;
    const size = k === 'head' ? 0.10 : 0.045;
    const mesh = new THREE.Mesh(new THREE.SphereGeometry(size, 12, 12), mat);
    scene.add(mesh);
    joints[k] = mesh;
  });

  // Build limbs (cylinder height=1, scaled per frame)
  const UP = new THREE.Vector3(0, 1, 0);
  const limbs = SKEL.map(([a, b]) => {
    const mesh = new THREE.Mesh(
      new THREE.CylinderGeometry(0.028, 0.028, 1, 8),
      lMat.clone()
    );
    scene.add(mesh);
    return { mesh, a, b };
  });

  // Drag-to-orbit state
  const drag = { active: false, px: 0, py: 0, theta: 0.6, phi: 1.1 };

  function onDown(cx, cy) { drag.active = true; drag.px = cx; drag.py = cy; }
  function onMove(cx, cy) {
    if (!drag.active) return;
    drag.theta -= (cx - drag.px) * 0.012;
    drag.phi    = Math.max(0.25, Math.min(Math.PI * 0.85, drag.phi + (cy - drag.py) * 0.012));
    drag.px = cx; drag.py = cy;
  }
  function onUp() { drag.active = false; }

  canvas.addEventListener('mousedown',  e => onDown(e.clientX, e.clientY));
  canvas.addEventListener('mousemove',  e => onMove(e.clientX, e.clientY));
  canvas.addEventListener('mouseup',    onUp);
  canvas.addEventListener('touchstart', e => { e.preventDefault(); onDown(e.touches[0].clientX, e.touches[0].clientY); }, { passive: false });
  canvas.addEventListener('touchmove',  e => { e.preventDefault(); onMove(e.touches[0].clientX, e.touches[0].clientY); }, { passive: false });
  canvas.addEventListener('touchend',   onUp);

  return { renderer, scene, camera, joints, limbs, drag, UP };
}

function _updateFigure(three, pose) {
  const { joints, limbs, UP } = three;
  JKEYS.forEach(k => {
    if (pose[k]) joints[k].position.set(...pose[k]);
  });
  limbs.forEach(({ mesh, a, b }) => {
    const v1 = joints[a].position;
    const v2 = joints[b].position;
    const dir = new THREE.Vector3().subVectors(v2, v1);
    const len = dir.length();
    mesh.position.copy(v1).lerp(v2, 0.5);
    mesh.scale.y = len > 0 ? len : 0.001;
    const n = dir.clone().normalize();
    if (n.dot(UP) < -0.9999) {
      mesh.quaternion.set(1, 0, 0, 0);
    } else {
      mesh.quaternion.setFromUnitVectors(UP, n);
    }
  });
}

function _lerpPose(a, b, t) {
  const out = {};
  JKEYS.forEach(k => {
    out[k] = [
      a[k][0] + (b[k][0] - a[k][0]) * t,
      a[k][1] + (b[k][1] - a[k][1]) * t,
      a[k][2] + (b[k][2] - a[k][2]) * t,
    ];
  });
  return out;
}

function startPose3D(exKey) {
  stopPose3D();
  const canvas = document.getElementById('pose-3d-canvas');
  if (!canvas) return;

  const cfg = POSE_ANIM[exKey];
  if (!cfg) return;
  const [startPose, endPose, labelStart, labelEnd, camDist, lookY] = cfg;

  const three = _buildThree(canvas);
  _three = three;

  const phaseEl = document.getElementById('fg-3d-phase');
  const lookAt  = new THREE.Vector3(0, lookY, 0);

  function frame() {
    three.animId = requestAnimationFrame(frame);
    const t = (Math.sin(Date.now() * 0.0018) + 1) / 2; // 0→1 smooth oscillation
    if (phaseEl) phaseEl.textContent = t < 0.5 ? labelStart : labelEnd;

    _updateFigure(three, _lerpPose(startPose, endPose, t));

    // Orbit camera
    const { drag } = three;
    const R = camDist;
    three.camera.position.set(
      R * Math.sin(drag.phi) * Math.sin(drag.theta),
      lookY  + R * Math.cos(drag.phi),
      R * Math.sin(drag.phi) * Math.cos(drag.theta)
    );
    three.camera.lookAt(lookAt);

    three.renderer.render(three.scene, three.camera);
  }
  frame();
}

function stopPose3D() {
  if (_three) {
    cancelAnimationFrame(_three.animId);
    _three.renderer.dispose();
    _three = null;
  }
}

function showFormGuide(exKey) {
  const guide = FORM_GUIDE[exKey];
  if (!guide) return;

  document.getElementById("fg-title").textContent = guide.name;

  // steps
  document.getElementById("fg-steps").innerHTML = guide.steps
    .map((s, i) => `<li><span class="fg-step-num">${i + 1}</span><span>${s}</span></li>`)
    .join("");

  // mistakes
  document.getElementById("fg-mistakes").innerHTML = guide.mistakes
    .map(m => `<li><span>${m.ico}</span><span>${m.text}</span></li>`)
    .join("");

  // camera tip
  document.getElementById("fg-cam-tip").textContent = guide.camTip;

  document.getElementById("form-guide-modal").classList.add("show");

  // Start 3D after a short delay so the canvas is rendered & sized
  setTimeout(() => startPose3D(exKey), 80);
}

document.getElementById("btn-show-form-guide").addEventListener("click", () => {
  const activeBtn = document.querySelector(".ex-btn.active");
  const exKey = activeBtn ? activeBtn.dataset.ex : "curl";
  showFormGuide(exKey);
});

document.getElementById("btn-fg-close").addEventListener("click", () => {
  stopPose3D();
  document.getElementById("form-guide-modal").classList.remove("show");
});

document.getElementById("btn-fg-done").addEventListener("click", () => {
  stopPose3D();
  document.getElementById("form-guide-modal").classList.remove("show");
  document.getElementById("setup-modal").classList.remove("show");
});

// ── camera setup guide data ───────────────────────────────────────────────────
const SETUP_GUIDE = {
  curl: {
    name:    "Bicep Curl",
    diagram: "📱 ➡️ 🧍",
    angle:   "Pure side view — 90° to your body",
    tips: [
      { ico: "📐", text: "Place your phone exactly to your side — not in front, not behind. The elbow angle only shows correctly from the side." },
      { ico: "📏", text: "Distance: 1.5 – 2 metres away so your full arm fits in frame." },
      { ico: "📍", text: "Height: waist level. Your shoulder, elbow and wrist must all be visible." },
      { ico: "💡", text: "Face a window or bright light so your body is well lit." },
    ],
  },
  squat: {
    name:    "Squat",
    diagram: "📱 ➡️ 🧍",
    angle:   "Pure side view — 90° to your body",
    tips: [
      { ico: "📐", text: "Phone must be exactly to your side to see the knee and hip angles clearly." },
      { ico: "📏", text: "Distance: 2 – 3 metres. Your full body (head to feet) must be in frame." },
      { ico: "📍", text: "Height: knee to hip level works best." },
      { ico: "🦵", text: "Make sure both legs are visible — not one hiding behind the other." },
    ],
  },
  pushup: {
    name:    "Push-up",
    diagram: "📱 ➡️ 🤸",
    angle:   "Side view, phone close to floor",
    tips: [
      { ico: "📐", text: "Phone to your side, 90° — same as squat but you're horizontal." },
      { ico: "📍", text: "Place phone on the floor or very low surface (e.g. a book). It should be at roughly your elbow height when down." },
      { ico: "📏", text: "Distance: 1.5 – 2 metres so your whole body fits (head to feet)." },
      { ico: "💡", text: "A well-lit room helps — avoid exercising with a bright window behind you." },
    ],
  },
  shoulder_press: {
    name:    "Shoulder Press",
    diagram: "📱 ➡️ 🙆",
    angle:   "Side view — arms must clear the frame overhead",
    tips: [
      { ico: "📐", text: "Phone to your exact side (90°) so the elbow path shows as you press overhead." },
      { ico: "📍", text: "Height: chest level. The camera needs to see your arms going overhead." },
      { ico: "📏", text: "Distance: 2 – 2.5 metres. Step back more if your raised arms go out of frame." },
      { ico: "⬆️",  text: "Make sure there's clear space above your head in the frame — no ceiling cut-off." },
    ],
  },
  lunge: {
    name:    "Lunge",
    diagram: "📱 ➡️ 🚶",
    angle:   "Side view — step forward (not toward the camera)",
    tips: [
      { ico: "📐", text: "Phone to your side (90°). Lunge forward/backward, never toward the camera." },
      { ico: "📏", text: "Distance: 2 – 3 metres so both legs are in frame at the bottom of the lunge." },
      { ico: "📍", text: "Height: knee level so the front knee angle is clearly visible." },
      { ico: "🦵", text: "Check the frame before starting — both feet should be visible even at full lunge depth." },
    ],
  },
  deadlift: {
    name:    "Deadlift",
    diagram: "📱 ➡️ 🏋️",
    angle:   "Side view — critical for back angle tracking",
    tips: [
      { ico: "📐", text: "Phone to your side (90°). Back angle is invisible from the front — side is essential." },
      { ico: "📍", text: "Height: hip level. The camera needs to see your shoulders, hips, knees and ankles." },
      { ico: "📏", text: "Distance: 2 – 2.5 metres. You lean forward a lot — make sure your head stays in frame." },
      { ico: "⚠️",  text: "Warm up first! Deadlift form matters most — fix any warnings before adding weight." },
    ],
  },
};

function showSetupModal(exKey) {
  const guide = SETUP_GUIDE[exKey];
  if (!guide) return;

  document.getElementById("setup-ex-name").textContent    = guide.name;
  document.getElementById("setup-diagram").textContent    = guide.diagram;
  document.getElementById("setup-angle-label").textContent = guide.angle;

  const tipsList = document.getElementById("setup-tips");
  tipsList.innerHTML = guide.tips
    .map(t => `<li><span class="ico">${t.ico}</span><span>${t.text}</span></li>`)
    .join("");

  document.getElementById("setup-modal").classList.add("show");
}

document.getElementById("btn-got-it").addEventListener("click", () => {
  document.getElementById("setup-modal").classList.remove("show");
});

// ── exercise buttons ──────────────────────────────────────────────────────────
document.querySelectorAll(".ex-btn").forEach(btn => {
  btn.addEventListener("click", () => {
    document.querySelectorAll(".ex-btn").forEach(b => b.classList.remove("active"));
    btn.classList.add("active");
    fetch("/api/phone/exercise", {
      method:  "POST",
      headers: { "Content-Type": "application/json" },
      body:    JSON.stringify({ exercise: btn.dataset.ex }),
    });
    // Show camera setup guide for this exercise
    showSetupModal(btn.dataset.ex);
  });
});

// ── action buttons ────────────────────────────────────────────────────────────
btnCam.addEventListener("click", () => {
  cameraRunning ? stopCamera() : startCamera();
});

document.getElementById("btn-flip").addEventListener("click", async () => {
  // Toggle between front and back camera
  facingMode = facingMode === "environment" ? "user" : "environment";
  if (cameraRunning) {
    stopCamera();
    await startCamera();
  }
});

btnReset.addEventListener("click", () => {
  fetch("/api/phone/reset", { method: "POST" });
  hReps.textContent     = "0";
  hSet.textContent      = "1·0";
  hAcc.textContent      = "—";
  phaseHint.textContent = "";
  banner.className      = "good";
  banner.textContent    = "Session reset";
  // reset voice state
  lastRepCount   = 0;
  lastWarnText   = "";
  lastWarnAt     = 0;
  goodFormStreak = 0;
  speak("Session reset");
});

// ── boot ──────────────────────────────────────────────────────────────────────
await initModel();
// Auto-start camera after model loads
await startCamera();
</script>
</body>
</html>"""


@app.route("/")
def index():
    return MOBILE_HTML


# ── startup ───────────────────────────────────────────────────────────────────

if __name__ == "__main__":
    port = int(os.environ.get("PORT", "5001"))

    if _CLOUD:
        # ── Cloud / Render mode: no SSL needed, Render provides HTTPS ──────────
        print("\n  AI GYM TRACKER — Cloud Mode (Render)")
        print(f"  Listening on port {port}")
        app.run(host="0.0.0.0", port=port, threaded=True, use_reloader=False)

    else:
        # ── Local mode: self-signed SSL so phone camera works over HTTPS ───────
        ip  = get_local_ip()
        url = f"https://{ip}:{port}"

        cert_path = Path("server.crt")
        key_path  = Path("server.key")
        ensure_cert(cert_path, key_path, ip)

        print("\n" + "=" * 56)
        print("  AI GYM TRACKER — Phone Camera Mode (Local)")
        print("=" * 56)
        print(f"  Local:   https://127.0.0.1:{port}")
        print(f"  Network: {url}")
        print("=" * 56)
        print("  ⚠  Phone will show a security warning (self-signed cert).")
        print("     iOS:     tap 'Show Details' → 'visit this website'")
        print("     Android: tap 'Advanced' → 'Proceed to site'")
        print("  Both devices must be on the SAME WiFi network.")
        print("=" * 56)
        print("  Scan this QR with your phone:\n")

        try:
            qr = qrcode.QRCode(border=1)
            qr.add_data(url)
            qr.make(fit=True)
            qr.print_ascii(invert=True)
        except Exception:
            print(f"  Open: {url}")

        print(f"\n  QR as image: {url}/qr.png")
        print("  Press Ctrl-C to stop.\n")

        ssl_context = (str(cert_path), str(key_path))
        app.run(host="0.0.0.0", port=port, threaded=True,
                use_reloader=False, ssl_context=ssl_context)
