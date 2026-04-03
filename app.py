"""
Day 6 — Flask API + MJPEG stream for the React dashboard.

Run from repo root:
  pip install -r requirements.txt
  python app.py

Then in another terminal:
  cd frontend && npm install && npm run dev
Open http://localhost:5173

Default port is 5001 (macOS often uses 5000 for AirPlay Receiver).
Override: PORT=8080 python app.py
"""

from __future__ import annotations

import os
import time

from flask import Flask, Response, jsonify, request
from flask_cors import CORS

from Model.workout_worker import WorkoutWorker

app = Flask(__name__)
CORS(app)
worker = WorkoutWorker(use_voice=True)


def _mjpeg_gen():
    boundary = b"frame"
    while True:
        jpg = worker.get_jpeg()
        if jpg:
            yield b"--" + boundary + b"\r\nContent-Type: image/jpeg\r\n\r\n" + jpg + b"\r\n"
        time.sleep(0.03)


@app.route("/video_feed")
def video_feed():
    return Response(
        _mjpeg_gen(),
        mimetype="multipart/x-mixed-replace; boundary=frame",
    )


@app.route("/api/stats")
def api_stats():
    return jsonify(worker.snapshot_stats())


@app.route("/api/start", methods=["POST"])
def api_start():
    worker.start()
    return jsonify({"ok": True})


@app.route("/api/stop", methods=["POST"])
def api_stop():
    worker.stop()
    return jsonify({"ok": True})


@app.route("/api/exercise", methods=["POST"])
def api_exercise():
    data = request.get_json(silent=True) or {}
    ex = data.get("exercise", "curl")
    worker.set_exercise(str(ex))
    return jsonify({"ok": True, "exercise": worker.rep_counter.exercise.label})


@app.route("/")
def index():
    return (
        "<!DOCTYPE html><html><head><meta charset='utf-8'><title>Gym API</title></head><body>"
        "<h1>AI Gym Tracker — Flask</h1>"
        "<p>Run the UI: <code>cd frontend && npm install && npm run dev</code> → "
        "<a href='http://localhost:5173'>http://localhost:5173</a></p>"
        "<ul>"
        "<li><a href='/video_feed'>/video_feed</a> (MJPEG)</li>"
        "<li><a href='/api/stats'>/api/stats</a></li>"
        "</ul></body></html>"
    )


if __name__ == "__main__":
    port = int(os.environ.get("PORT", "5001"))
    print(f"Flask: http://127.0.0.1:{port}")
    print("API: /api/stats  /api/start  /api/stop  /api/exercise  MJPEG: /video_feed")
    app.run(host="0.0.0.0", port=port, threaded=True, use_reloader=False)
