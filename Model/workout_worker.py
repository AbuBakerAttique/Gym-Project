"""Background camera + pose + annotated JPEG for Flask MJPEG (Day 6)."""

from __future__ import annotations

import threading
import time
from typing import Optional

import cv2
import numpy as np

from .angle_utils import calculate_angle
from .form_checker import FormSession, check_form
from .mp_utils import create_pose_runner, use_legacy_solutions
from .rep_counter import Exercise, RepCounter
from .voice_feedback import VoiceAnnouncer

SKELETON_CONNECTIONS = [
    (11, 12), (11, 23), (12, 24), (23, 24),
    (11, 13), (13, 15), (12, 14), (14, 16),
    (23, 25), (25, 27), (24, 26), (26, 28),
]

LANDMARK_NAMES = {
    11: "L.Shoulder", 12: "R.Shoulder",
    13: "L.Elbow", 14: "R.Elbow",
    15: "L.Wrist", 16: "R.Wrist",
    23: "L.Hip", 24: "R.Hip",
    25: "L.Knee", 26: "R.Knee",
    27: "L.Ankle", 28: "R.Ankle",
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
    x, y = org
    outline = thickness + 2
    for ox, oy in ((-1, 0), (1, 0), (0, -1), (0, 1), (-1, -1), (1, -1), (-1, 1), (1, 1)):
        cv2.putText(
            frame, text, (x + ox, y + oy), font, scale, (0, 0, 0), outline, cv2.LINE_AA,
        )
    cv2.putText(frame, text, org, font, scale, color_bgr, thickness, cv2.LINE_AA)


def _draw_angle_label(frame, lm, w: int, h: int, text: str, dx: int = 12, dy: int = -8) -> None:
    x = int(lm.x * w) + dx
    y = int(lm.y * h) + dy
    _put_text_outline(
        frame, text, (x, y), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (0, 200, 255), 1,
    )


_BLANK = np.zeros((480, 640, 3), dtype=np.uint8)
cv2.putText(
    _BLANK,
    "Press Start workout in the browser",
    (80, 240),
    cv2.FONT_HERSHEY_SIMPLEX,
    0.7,
    (200, 200, 200),
    2,
    cv2.LINE_AA,
)
_, _IDLE_JPEG = cv2.imencode(".jpg", _BLANK, [cv2.IMWRITE_JPEG_QUALITY, 80])


class WorkoutWorker:
    def __init__(self, use_voice: bool = True) -> None:
        self._lock = threading.Lock()
        self._jpeg: bytes = _IDLE_JPEG.tobytes()
        self._active = False
        self._thread: Optional[threading.Thread] = None
        self.rep_counter = RepCounter()
        self.form_session = FormSession()
        self.voice = VoiceAnnouncer(cooldown_sec=4.0) if use_voice else None
        self._prev_warnings: frozenset[str] = frozenset()
        self._good_form_frames = 0
        self._last_warnings: list[str] = []
        self._is_good_form = True

    def get_jpeg(self) -> bytes:
        with self._lock:
            return self._jpeg

    def snapshot_stats(self) -> dict:
        with self._lock:
            rc, fs = self.rep_counter, self.form_session
            alive = self._thread is not None and self._thread.is_alive()
            return {
                "running": self._active and alive,
                "total_reps": rc.total_reps,
                "set_number": rc.set_number,
                "reps_in_set": rc.reps_in_set,
                "reps_per_set": rc.reps_per_set,
                "exercise": rc.exercise.label,
                "form_accuracy": round(fs.accuracy_pct, 1),
                "form_frames": fs.total_frames,
                "warnings": list(self._last_warnings),
                "form_ok": self._is_good_form,
            }

    def set_exercise(self, name: str) -> None:
        key = (name or "curl").strip().lower()
        m = {
            "curl": Exercise.CURL,
            "bicep curl": Exercise.CURL,
            "squat": Exercise.SQUAT,
            "squats": Exercise.SQUAT,
            "pushup": Exercise.PUSHUP,
            "push-up": Exercise.PUSHUP,
            "push_up": Exercise.PUSHUP,
        }
        ex = m.get(key, Exercise.CURL)
        with self._lock:
            changed = ex != self.rep_counter.exercise
            self.rep_counter.set_exercise(ex)
            if changed:
                self.form_session = FormSession()
                self._prev_warnings = frozenset()
                self._good_form_frames = 0

    def start(self) -> None:
        if self._thread is not None and self._thread.is_alive():
            self._active = True
            return
        self._active = True
        self._thread = threading.Thread(target=self._run_loop, daemon=True)
        self._thread.start()

    def stop(self) -> None:
        self._active = False
        if self._thread is not None:
            self._thread.join(timeout=8.0)
            self._thread = None
        with self._lock:
            self._jpeg = _IDLE_JPEG.tobytes()

    def _run_loop(self) -> None:
        cap = cv2.VideoCapture(0)
        if not cap.isOpened():
            self._active = False
            return
        cap.set(cv2.CAP_PROP_FRAME_WIDTH, 640)
        cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)

        legacy = use_legacy_solutions()
        if not legacy:
            from mediapipe.tasks.python.vision.core.image import Image as MpTaskImage
            from mediapipe.tasks.python.vision.core.image import ImageFormat as MpImageFormat

        frame_ts_ms = 0
        with create_pose_runner() as pose:
            while self._active:
                form_warnings: list[str] = []
                is_good = True

                ok, frame = cap.read()
                if not ok:
                    break

                frame = cv2.flip(frame, 1)
                rgb_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)

                if legacy:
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
                    det = pose.detect_for_video(mp_image, frame_ts_ms)
                    landmarks = det.pose_landmarks[0] if det.pose_landmarks else None

                frame = cv2.cvtColor(rgb_frame, cv2.COLOR_RGB2BGR)

                if landmarks:
                    h, w, _ = frame.shape
                    le = calculate_angle(landmarks[11], landmarks[13], landmarks[15])
                    re = calculate_angle(landmarks[12], landmarks[14], landmarks[16])
                    lk = calculate_angle(landmarks[23], landmarks[25], landmarks[27])
                    rk = calculate_angle(landmarks[24], landmarks[26], landmarks[28])
                    lh = calculate_angle(landmarks[11], landmarks[23], landmarks[25])
                    rh = calculate_angle(landmarks[12], landmarks[24], landmarks[26])

                    is_good, form_warnings = check_form(
                        self.rep_counter.exercise,
                        landmarks,
                        le=le,
                        re=re,
                        lk=lk,
                        rk=rk,
                        lh=lh,
                        rh=rh,
                    )
                    self.form_session.tick(is_good, form_warnings)

                    if is_good:
                        self._good_form_frames += 1
                    else:
                        self._good_form_frames = 0
                    if self.voice and self._good_form_frames >= 120:
                        self.voice.speak("Good form, keep going!")
                        self._good_form_frames = 0

                    if is_good:
                        line_col = (0, 255, 0)
                        dot_fill = (0, 230, 0)
                        dot_ring = (0, 120, 0)
                    else:
                        line_col = (80, 80, 255)
                        dot_fill = (60, 60, 255)
                        dot_ring = (30, 30, 180)

                    for idx, lm in enumerate(landmarks):
                        cx, cy = int(lm.x * w), int(lm.y * h)
                        if idx >= 11:
                            ds = 8 if idx in LANDMARK_NAMES else 4
                            cv2.circle(frame, (cx, cy), ds, dot_fill, -1)
                            cv2.circle(frame, (cx, cy), ds, dot_ring, 2)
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

                    for a, b in SKELETON_CONNECTIONS:
                        s, e = landmarks[a], landmarks[b]
                        cv2.line(
                            frame,
                            (int(s.x * w), int(s.y * h)),
                            (int(e.x * w), int(e.y * h)),
                            line_col,
                            3,
                        )

                    _draw_angle_label(frame, landmarks[13], w, h, f"L Elbow {le:.0f}", dx=-70, dy=-10)
                    _draw_angle_label(frame, landmarks[14], w, h, f"R Elbow {re:.0f}", dx=8, dy=-10)
                    _draw_angle_label(frame, landmarks[25], w, h, f"L Knee {lk:.0f}", dx=-65, dy=18)
                    _draw_angle_label(frame, landmarks[26], w, h, f"R Knee {rk:.0f}", dx=8, dy=18)
                    _draw_angle_label(frame, landmarks[23], w, h, f"L Hip {lh:.0f}", dx=-60, dy=-22)
                    _draw_angle_label(frame, landmarks[24], w, h, f"R Hip {rh:.0f}", dx=8, dy=-22)

                    counted = self.rep_counter.update(le, re, lk, rk)
                    if self.voice and counted:
                        self.voice.speak("Great rep!")
                    new_w = [m for m in form_warnings if m not in self._prev_warnings]
                    self._prev_warnings = frozenset(form_warnings)
                    if self.voice:
                        for wm in new_w[:1]:
                            self.voice.speak_form_warning(wm)

                    track_ang = self.rep_counter.tracking_angle(le, re, lk, rk)
                    acc = self.form_session.accuracy_pct
                    rc = self.rep_counter
                    joined_fw = " | ".join(form_warnings)
                    form_line = (
                        "Form: OK"
                        if is_good
                        else "Form: "
                        + (joined_fw if len(joined_fw) <= 52 else joined_fw[:49] + "...")
                    )
                    y0, lh_line = 24, 22
                    panel = [
                        f"L Elbow: {le:.0f}   R Elbow: {re:.0f}",
                        f"L Knee:  {lk:.0f}   R Knee:  {rk:.0f}",
                        f"Track: {track_ang:.0f}  ({rc.exercise.label})",
                        f"Set {rc.set_number}  |  Reps {rc.reps_in_set}/{rc.reps_per_set}  |  Total {rc.total_reps}",
                        rc.phase_hint(),
                        f"Form accuracy: {acc:.1f}%",
                        form_line,
                    ]
                    px1, py1 = 4, 4
                    px2 = min(270, w - 220)
                    py2 = y0 + len(panel) * lh_line + 10
                    cv2.rectangle(frame, (px1, py1), (px2, py2), (20, 20, 20), -1)
                    cv2.rectangle(frame, (px1, py1), (px2, py2), (60, 60, 60), 1)
                    for i, line in enumerate(panel):
                        y = y0 + i * lh_line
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
                    self._good_form_frames = 0
                    _put_text_outline(
                        frame,
                        "No person detected",
                        (50, 50),
                        cv2.FONT_HERSHEY_SIMPLEX,
                        0.7,
                        (80, 80, 255),
                        2,
                    )

                _put_text_outline(
                    frame,
                    "AI Gym Tracker | Web dashboard",
                    (10, frame.shape[0] - 10),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.45,
                    (240, 240, 240),
                    1,
                )

                ok_enc, buf = cv2.imencode(".jpg", frame, [cv2.IMWRITE_JPEG_QUALITY, 82])
                if ok_enc:
                    blob = buf.tobytes()
                    has_pose = landmarks is not None
                    with self._lock:
                        self._jpeg = blob
                        self._last_warnings = list(form_warnings) if has_pose else []
                        self._is_good_form = is_good if has_pose else True

                time.sleep(0.001)

        cap.release()
        self._active = False
        if self.voice:
            try:
                self.voice.close()
            except Exception:
                pass
            self.voice = VoiceAnnouncer(cooldown_sec=4.0)
