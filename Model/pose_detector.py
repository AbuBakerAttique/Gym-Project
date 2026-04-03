# ============================================================
# AI GYM TRACKER - Day 5: Voice + session summary + JSON log
# ============================================================
# Run from repo root: python run_pose.py   or   python -m Model.pose_detector
# ============================================================

# --- SECTION 1: IMPORTS ---
import time
import urllib.request
from datetime import datetime
from pathlib import Path

import cv2                  # OpenCV — handles webcam and display
import numpy as np          # NumPy — math and array operations
import mediapipe as mp

from .angle_utils import calculate_angle
from .form_checker import FormSession, check_form
from .rep_counter import Exercise, RepCounter
from .session_export import mistake_counts, save_session_json, show_summary_screen, utc_timestamp
from .voice_feedback import VoiceAnnouncer


def _ensure_pose_landmarker_model() -> Path:
    """Tasks API builds (e.g. Python 3.14) ship no bundled .task file; download once to cache."""
    cache_dir = Path.home() / ".cache" / "gym-project"
    model_path = cache_dir / "pose_landmarker_lite.task"
    if model_path.is_file():
        return model_path
    cache_dir.mkdir(parents=True, exist_ok=True)
    url = (
        "https://storage.googleapis.com/mediapipe-models/pose_landmarker/"
        "pose_landmarker_lite/float16/latest/pose_landmarker_lite.task"
    )
    print("First run: downloading pose model (lite, ~5 MB)...")
    req = urllib.request.Request(url, headers={"User-Agent": "Gym-Project/1"})
    with urllib.request.urlopen(req, timeout=120) as resp, open(model_path, "wb") as f:
        f.write(resp.read())
    print("Model cached at:", model_path)
    return model_path


# Full MediaPipe wheels expose mp.solutions.pose; slim Tasks-only wheels (e.g. cp314) do not.
_USE_LEGACY_SOLUTIONS = hasattr(mp, "solutions")


# --- SECTION 3: DEFINE SKELETON CONNECTIONS ---
SKELETON_CONNECTIONS = [
    (11, 12),
    (11, 23),
    (12, 24),
    (23, 24),
    (11, 13),
    (13, 15),
    (12, 14),
    (14, 16),
    (23, 25),
    (25, 27),
    (24, 26),
    (26, 28),
]

LANDMARK_NAMES = {
    11: "L.Shoulder", 12: "R.Shoulder",
    13: "L.Elbow",    14: "R.Elbow",
    15: "L.Wrist",    16: "R.Wrist",
    23: "L.Hip",      24: "R.Hip",
    25: "L.Knee",     26: "R.Knee",
    27: "L.Ankle",    28: "R.Ankle",
}


def _put_text_outline(
    frame,
    text: str,
    org: tuple[int, int],
    font: int,
    scale: float,
    color_bgr: tuple[int, int, int],
    thickness: int = 1,
) -> None:
    """Draw text with a black outline so it stays readable on any background."""
    x, y = org
    outline = thickness + 2
    for ox, oy in ((-1, 0), (1, 0), (0, -1), (0, 1), (-1, -1), (1, -1), (-1, 1), (1, 1)):
        cv2.putText(
            frame,
            text,
            (x + ox, y + oy),
            font,
            scale,
            (0, 0, 0),
            outline,
            cv2.LINE_AA,
        )
    cv2.putText(frame, text, org, font, scale, color_bgr, thickness, cv2.LINE_AA)


def _draw_angle_label(
    frame,
    lm,
    w: int,
    h: int,
    text: str,
    dx: int = 12,
    dy: int = -8,
) -> None:
    """Draw angle text offset from a landmark (pixel coords)."""
    x = int(lm.x * w) + dx
    y = int(lm.y * h) + dy
    _put_text_outline(
        frame,
        text,
        (x, y),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.45,
        (0, 200, 255),
        1,
    )


# Project root (parent of Model/)
_PROJECT_ROOT = Path(__file__).resolve().parent.parent

# --- SECTION 4: OPEN WEBCAM ---
cap = cv2.VideoCapture(0)

if not cap.isOpened():
    print("ERROR: Could not open webcam.")
    print("Make sure your camera is connected and not used by another app.")
    exit()

cap.set(cv2.CAP_PROP_FRAME_WIDTH, 640)
cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)

print("=" * 50)
print("  AI GYM TRACKER - Day 5")
print("  1=curl  2=squat  3=push-up  q=quit  |  voice + summary + JSON")
print("=" * 50)


# --- SECTION 5: START POSE DETECTION ---
if _USE_LEGACY_SOLUTIONS:
    _pose_runner = mp.solutions.pose.Pose(
        min_detection_confidence=0.5,
        min_tracking_confidence=0.5,
        model_complexity=1,
    )
else:
    from mediapipe.tasks.python import BaseOptions
    from mediapipe.tasks.python.vision import PoseLandmarker, PoseLandmarkerOptions, RunningMode
    from mediapipe.tasks.python.vision.core.image import Image as MpTaskImage
    from mediapipe.tasks.python.vision.core.image import ImageFormat as MpImageFormat

    _model_path = _ensure_pose_landmarker_model()
    _pose_runner = PoseLandmarker.create_from_options(
        PoseLandmarkerOptions(
            base_options=BaseOptions(model_asset_path=str(_model_path)),
            running_mode=RunningMode.VIDEO,
            min_pose_detection_confidence=0.5,
            min_pose_presence_confidence=0.5,
            min_tracking_confidence=0.5,
        )
    )

rep_counter = RepCounter()
form_session = FormSession()
voice = VoiceAnnouncer(cooldown_sec=4.0)
session_t0 = 0.0

with _pose_runner as pose:

    session_t0 = time.perf_counter()
    frame_ts_ms = 0
    prev_form_warnings: frozenset[str] = frozenset()
    good_form_frames = 0

    while cap.isOpened():

        success, frame = cap.read()

        if not success:
            print("ERROR: Can't receive frame from camera.")
            break

        frame = cv2.flip(frame, 1)
        rgb_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)

        if _USE_LEGACY_SOLUTIONS:
            rgb_frame.flags.writeable = False
            results = pose.process(rgb_frame)
            rgb_frame.flags.writeable = True
            landmarks = results.pose_landmarks.landmark if results.pose_landmarks else None
        else:
            frame_ts_ms += 33
            mp_image = MpTaskImage(
                MpImageFormat.SRGB,
                np.ascontiguousarray(rgb_frame),
            )
            detection = pose.detect_for_video(mp_image, frame_ts_ms)
            landmarks = (
                detection.pose_landmarks[0] if detection.pose_landmarks else None
            )

        frame = cv2.cvtColor(rgb_frame, cv2.COLOR_RGB2BGR)

        if landmarks:

            h, w, _ = frame.shape

            le = calculate_angle(landmarks[11], landmarks[13], landmarks[15])
            re = calculate_angle(landmarks[12], landmarks[14], landmarks[16])
            lk = calculate_angle(landmarks[23], landmarks[25], landmarks[27])
            rk = calculate_angle(landmarks[24], landmarks[26], landmarks[28])
            lh = calculate_angle(landmarks[11], landmarks[23], landmarks[25])
            rh = calculate_angle(landmarks[12], landmarks[24], landmarks[26])

            is_good_form, form_warnings = check_form(
                rep_counter.exercise,
                landmarks,
                le=le,
                re=re,
                lk=lk,
                rk=rk,
                lh=lh,
                rh=rh,
            )
            form_session.tick(is_good_form, form_warnings)

            if is_good_form:
                good_form_frames += 1
            else:
                good_form_frames = 0
            if good_form_frames >= 120:
                voice.speak("Good form, keep going!")
                good_form_frames = 0

            if is_good_form:
                line_col = (0, 255, 0)
                dot_fill = (0, 230, 0)
                dot_ring = (0, 120, 0)
            else:
                line_col = (80, 80, 255)
                dot_fill = (60, 60, 255)
                dot_ring = (30, 30, 180)

            for idx, lm in enumerate(landmarks):
                cx = int(lm.x * w)
                cy = int(lm.y * h)

                if idx >= 11:
                    dot_size = 8 if idx in LANDMARK_NAMES else 4
                    cv2.circle(frame, (cx, cy), dot_size, dot_fill, -1)
                    cv2.circle(frame, (cx, cy), dot_size, dot_ring, 2)

                    if idx in LANDMARK_NAMES:
                        _put_text_outline(
                            frame,
                            LANDMARK_NAMES[idx],
                            (cx + 10, cy - 10),
                            cv2.FONT_HERSHEY_SIMPLEX,
                            0.4,
                            (255, 255, 255),
                            1,
                        )

            for connection in SKELETON_CONNECTIONS:
                start_idx, end_idx = connection
                start = landmarks[start_idx]
                end = landmarks[end_idx]
                start_point = (int(start.x * w), int(start.y * h))
                end_point = (int(end.x * w), int(end.y * h))
                cv2.line(frame, start_point, end_point, line_col, 3)

            _draw_angle_label(frame, landmarks[13], w, h, f"L Elbow {le:.0f}", dx=-70, dy=-10)
            _draw_angle_label(frame, landmarks[14], w, h, f"R Elbow {re:.0f}", dx=8, dy=-10)
            _draw_angle_label(frame, landmarks[25], w, h, f"L Knee {lk:.0f}", dx=-65, dy=18)
            _draw_angle_label(frame, landmarks[26], w, h, f"R Knee {rk:.0f}", dx=8, dy=18)
            _draw_angle_label(frame, landmarks[23], w, h, f"L Hip {lh:.0f}", dx=-60, dy=-22)
            _draw_angle_label(frame, landmarks[24], w, h, f"R Hip {rh:.0f}", dx=8, dy=-22)

            counted = rep_counter.update(le, re, lk, rk)
            if counted:
                voice.speak("Great rep!")
            new_warnings = [msg for msg in form_warnings if msg not in prev_form_warnings]
            prev_form_warnings = frozenset(form_warnings)
            for warn_msg in new_warnings[:1]:
                voice.speak_form_warning(warn_msg)

            track_ang = rep_counter.tracking_angle(le, re, lk, rk)

            if is_good_form:
                form_line = "Form: OK"
            else:
                joined = " | ".join(form_warnings)
                form_line = "Form: " + (joined if len(joined) <= 52 else joined[:49] + "...")
            acc = form_session.accuracy_pct

            y0 = 24
            line_h = 22
            panel = [
                f"L Elbow: {le:.0f}   R Elbow: {re:.0f}",
                f"L Knee:  {lk:.0f}   R Knee:  {rk:.0f}",
                f"L Hip:   {lh:.0f}   R Hip:   {rh:.0f}",
                f"Track angle: {track_ang:.0f}  ({rep_counter.exercise.label})",
                (
                    f"Set {rep_counter.set_number}  |  "
                    f"This set {rep_counter.reps_in_set}/{rep_counter.reps_per_set}  |  "
                    f"Total reps {rep_counter.total_reps}"
                ),
                rep_counter.phase_hint(),
                f"Session form accuracy: {acc:.1f}%",
                form_line,
            ]
            px1, py1 = 4, 4
            px2 = min(270, w - 220)
            py2 = y0 + len(panel) * line_h + 10
            cv2.rectangle(frame, (px1, py1), (px2, py2), (20, 20, 20), -1)
            cv2.rectangle(frame, (px1, py1), (px2, py2), (60, 60, 60), 1)
            for i, line in enumerate(panel):
                y = y0 + i * line_h
                _put_text_outline(
                    frame,
                    line,
                    (10, y),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.5 if i < len(panel) - 2 else 0.4,
                    (0, 220, 255),
                    1,
                )

            if form_warnings:
                wx = max(px2 + 12, w - 360)
                for i, msg in enumerate(form_warnings[:4]):
                    _put_text_outline(
                        frame,
                        msg,
                        (wx, 26 + i * 24),
                        cv2.FONT_HERSHEY_SIMPLEX,
                        0.48,
                        (120, 180, 255),
                        1,
                    )

        else:
            good_form_frames = 0
            _put_text_outline(
                frame,
                "No person detected - stand in front of the camera",
                (50, 50),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.7,
                (80, 80, 255),
                2,
            )

        _put_text_outline(
            frame,
            "Day 5 | q ends session (summary + save) | 1-3 exercise",
            (10, frame.shape[0] - 10),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.45,
            (240, 240, 240),
            1,
        )

        cv2.imshow("AI Gym Tracker - Day 5", frame)

        key = cv2.waitKey(1) & 0xFF
        if key == ord("q"):
            print("\nQuitting... Goodbye!")
            break
        if key == ord("1"):
            rep_counter.set_exercise(Exercise.CURL)
        elif key == ord("2"):
            rep_counter.set_exercise(Exercise.SQUAT)
        elif key == ord("3"):
            rep_counter.set_exercise(Exercise.PUSHUP)


# --- SECTION 7: CLEANUP + DAY 5 SUMMARY ---
session_duration = time.perf_counter() - session_t0

cap.release()
cv2.destroyAllWindows()
print("Camera released.")

mc = mistake_counts(form_session.errors_log)
top_mistakes = mc[:8]
sets_done = max(0, rep_counter.set_number - 1)

payload = {
    "ended_at_utc": utc_timestamp(),
    "duration_sec": round(session_duration, 2),
    "total_reps": rep_counter.total_reps,
    "full_sets_completed": sets_done,
    "current_set_number": rep_counter.set_number,
    "reps_in_current_set": rep_counter.reps_in_set,
    "reps_per_set": rep_counter.reps_per_set,
    "last_exercise": rep_counter.exercise.label,
    "form_accuracy_pct": round(form_session.accuracy_pct, 2),
    "form_frames_analyzed": form_session.total_frames,
    "mistake_counts": dict(mc),
    "issues_chronological_tail": form_session.errors_log[-50:],
}

_sessions_dir = _PROJECT_ROOT / "sessions"
_file_stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
_json_path = _sessions_dir / f"session_{_file_stamp}.json"
save_session_json(_json_path, payload)

_lines = [
    "SESSION SUMMARY",
    f"Duration: {session_duration:.0f} s",
    f"Total reps: {rep_counter.total_reps}",
    f"Full sets completed (x{rep_counter.reps_per_set}): {sets_done}",
    f"Now on set {rep_counter.set_number}  |  Reps in set: {rep_counter.reps_in_set}",
    f"Form accuracy: {form_session.accuracy_pct:.1f}%  ({form_session.total_frames} frames)",
    f"Last exercise: {rep_counter.exercise.label}",
    "",
    "Most common issues:",
]
for msg, cnt in top_mistakes:
    _lines.append(f"  {cnt}x  {msg}")
if not top_mistakes:
    _lines.append("  (none logged)")
_lines.append("")
_lines.append(f"Saved: {_json_path.name}")

show_summary_screen(_lines, "AI Gym Tracker - Session summary")

try:
    voice.close()
except Exception:
    pass

print("Windows closed.")
print(f"Session JSON: {_json_path}")
if form_session.total_frames > 0:
    print(f"Form accuracy: {form_session.accuracy_pct:.1f}%")
