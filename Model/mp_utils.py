"""MediaPipe pose setup without importing pose_detector (avoids running the CLI script)."""

from __future__ import annotations

import urllib.request
from pathlib import Path

import mediapipe as mp


def use_legacy_solutions() -> bool:
    return hasattr(mp, "solutions")


def ensure_landmarker_model_path() -> Path:
    cache_dir = Path.home() / ".cache" / "gym-project"
    model_path = cache_dir / "pose_landmarker_lite.task"
    if model_path.is_file():
        return model_path
    cache_dir.mkdir(parents=True, exist_ok=True)
    url = (
        "https://storage.googleapis.com/mediapipe-models/pose_landmarker/"
        "pose_landmarker_lite/float16/latest/pose_landmarker_lite.task"
    )
    req = urllib.request.Request(url, headers={"User-Agent": "Gym-Project/1"})
    with urllib.request.urlopen(req, timeout=120) as resp, open(model_path, "wb") as f:
        f.write(resp.read())
    return model_path


def create_pose_runner():
    """Return a context-managed pose runner (legacy Pose or Tasks PoseLandmarker)."""
    if use_legacy_solutions():
        return mp.solutions.pose.Pose(
            min_detection_confidence=0.5,
            min_tracking_confidence=0.5,
            model_complexity=1,
        )
    from mediapipe.tasks.python import BaseOptions
    from mediapipe.tasks.python.vision import PoseLandmarker, PoseLandmarkerOptions, RunningMode
    model_path = ensure_landmarker_model_path()
    return PoseLandmarker.create_from_options(
        PoseLandmarkerOptions(
            base_options=BaseOptions(model_asset_path=str(model_path)),
            running_mode=RunningMode.VIDEO,
            min_pose_detection_confidence=0.5,
            min_pose_presence_confidence=0.5,
            min_tracking_confidence=0.5,
        )
    )
