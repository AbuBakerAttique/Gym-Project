"""
PhoneSession — processes MediaPipe landmark data sent from the phone browser.

The phone runs MediaPipe.js client-side (its own camera, its own GPU),
detects the 33 body landmarks, and POSTs them as JSON to /api/landmarks.
This module receives those landmarks, runs the same rep-counting and
form-checking logic used by WorkoutWorker, and returns live stats.

No webcam is opened here — the phone is the camera.
"""

from __future__ import annotations

import threading
from typing import Any


from .angle_utils import calculate_angle
from .form_checker import FormSession, check_form
from .rep_counter import Exercise, RepCounter


class _LM:
    """
    Thin wrapper so plain dicts from JSON work with calculate_angle()
    and check_form() — both of which expect objects with .x / .y / .z.
    """
    __slots__ = ("x", "y", "z", "visibility")

    def __init__(self, d: dict) -> None:
        self.x = float(d.get("x", 0.0))
        self.y = float(d.get("y", 0.0))
        self.z = float(d.get("z", 0.0))
        self.visibility = float(d.get("visibility", 1.0))


_EXERCISE_MAP: dict[str, Exercise] = {
    "curl":           Exercise.CURL,
    "bicep curl":     Exercise.CURL,
    "bicep_curl":     Exercise.CURL,
    "squat":          Exercise.SQUAT,
    "squats":         Exercise.SQUAT,
    "pushup":         Exercise.PUSHUP,
    "push-up":        Exercise.PUSHUP,
    "push_up":        Exercise.PUSHUP,
    "press":          Exercise.SHOULDER_PRESS,
    "shoulder press": Exercise.SHOULDER_PRESS,
    "shoulder_press": Exercise.SHOULDER_PRESS,
    "lunge":          Exercise.LUNGE,
    "lunges":         Exercise.LUNGE,
    "deadlift":       Exercise.DEADLIFT,
    "deadlifts":      Exercise.DEADLIFT,
    "dl":             Exercise.DEADLIFT,
}


class PhoneSession:
    """
    Thread-safe session that accepts landmark lists from the phone and
    returns rep / form stats.

    Usage:
        session = PhoneSession()
        # inside Flask route:
        stats = session.process(request.json["landmarks"])
    """

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self.rep_counter = RepCounter()
        self.form_session = FormSession()
        self._last_warnings: list[str] = []
        self._is_good_form: bool = True
        self._prev_warnings: frozenset[str] = frozenset()

    # ── public API ───────────────────────────────────────────────────────────

    def set_exercise(self, name: str) -> None:
        ex = _EXERCISE_MAP.get((name or "curl").strip().lower(), Exercise.CURL)
        with self._lock:
            if ex != self.rep_counter.exercise:
                self.rep_counter.set_exercise(ex)
                self.form_session = FormSession()
                self._prev_warnings = frozenset()

    def process(self, raw: list[dict[str, Any]]) -> dict:
        """
        Accept a list of 33 landmark dicts from MediaPipe.js and return stats.

        raw format (same as MediaPipe Tasks Vision JS NormalizedLandmark):
            [{"x": 0.52, "y": 0.31, "z": -0.02, "visibility": 0.99}, ...]
        """
        if not raw or len(raw) < 29:
            return self.snapshot()

        lms = [_LM(d) for d in raw]

        # calculate the six angles we care about
        le = calculate_angle(lms[11], lms[13], lms[15])   # left elbow
        re = calculate_angle(lms[12], lms[14], lms[16])   # right elbow
        lk = calculate_angle(lms[23], lms[25], lms[27])   # left knee
        rk = calculate_angle(lms[24], lms[26], lms[28])   # right knee
        lh = calculate_angle(lms[11], lms[23], lms[25])   # left hip
        rh = calculate_angle(lms[12], lms[24], lms[26])   # right hip

        with self._lock:
            is_good, warnings = check_form(
                self.rep_counter.exercise, lms,
                le=le, re=re, lk=lk, rk=rk, lh=lh, rh=rh,
            )
            self.form_session.tick(is_good, warnings)
            self.rep_counter.update(le, re, lk, rk, lh, rh)
            self._is_good_form = is_good
            self._last_warnings = list(warnings)
            self._prev_warnings = frozenset(warnings)

        return self.snapshot()

    def reset(self) -> None:
        """Reset counters for a new workout session."""
        with self._lock:
            ex = self.rep_counter.exercise
            self.rep_counter = RepCounter()
            self.rep_counter.set_exercise(ex)
            self.form_session = FormSession()
            self._last_warnings = []
            self._is_good_form = True
            self._prev_warnings = frozenset()

    def snapshot(self) -> dict:
        with self._lock:
            rc = self.rep_counter
            fs = self.form_session
            return {
                "total_reps":    rc.total_reps,
                "set_number":    rc.set_number,
                "reps_in_set":   rc.reps_in_set,
                "reps_per_set":  rc.reps_per_set,
                "exercise":      rc.exercise.label,
                "form_accuracy": round(fs.accuracy_pct, 1),
                "form_frames":   fs.total_frames,
                "warnings":      list(self._last_warnings),
                "form_ok":       self._is_good_form,
                "phase_hint":    rc.phase_hint(),
            }
