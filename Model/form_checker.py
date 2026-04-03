"""Exercise-specific form rules and session accuracy (Day 4)."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, List, Tuple

from .angle_utils import calculate_angle
from .rep_counter import Exercise


# Normalized-image heuristics (front webcam, mirrored).
ELBOW_SHOULDER_MAX_X = 0.14
BACK_MIN_HIP_ANGLE = 158.0
KNEE_OVER_FOOT_MAX_X = 0.14
SQUAT_KNEE_DEEP_MIN = 95.0
SQUAT_KNEE_DEEP_MAX = 145.0
PUSHUP_BODY_LINE_MIN = 155.0


def check_form(
    exercise: Exercise,
    landmarks: List[Any],
    *,
    le: float,
    re: float,
    lk: float,
    rk: float,
    lh: float,
    rh: float,
) -> Tuple[bool, List[str]]:
    """Return (good_form, warning_messages) for the active exercise."""
    warnings: List[str] = []

    if exercise == Exercise.CURL:
        lx = abs(float(landmarks[11].x) - float(landmarks[13].x))
        rx = abs(float(landmarks[12].x) - float(landmarks[14].x))
        if max(lx, rx) > ELBOW_SHOULDER_MAX_X:
            warnings.append("Keep elbows in!")

    elif exercise == Exercise.SQUAT:
        if min(lh, rh) < BACK_MIN_HIP_ANGLE:
            warnings.append("Straighten your back!")
        lf = abs(float(landmarks[25].x) - float(landmarks[27].x))
        rf = abs(float(landmarks[26].x) - float(landmarks[28].x))
        if max(lf, rf) > KNEE_OVER_FOOT_MAX_X:
            warnings.append("Keep knees over feet!")
        avg_k = (lk + rk) * 0.5
        if SQUAT_KNEE_DEEP_MIN < avg_k < SQUAT_KNEE_DEEP_MAX:
            warnings.append("Go deeper!")

    else:  # PUSHUP
        l_line = calculate_angle(landmarks[11], landmarks[23], landmarks[27])
        r_line = calculate_angle(landmarks[12], landmarks[24], landmarks[28])
        if min(l_line, r_line) < PUSHUP_BODY_LINE_MIN:
            warnings.append("Keep body in a straight line!")

    return (len(warnings) == 0, warnings)


@dataclass
class FormSession:
    """Tracks correct vs total frames and a compact issue log for session summary."""

    correct_frames: int = 0
    total_frames: int = 0
    errors_log: List[str] = field(default_factory=list)
    _last_logged: str | None = field(default=None, repr=False)

    def tick(self, is_good: bool, warnings: List[str]) -> None:
        self.total_frames += 1
        if is_good:
            self.correct_frames += 1
            self._last_logged = None
            return
        primary = warnings[0] if warnings else "Form issue"
        if primary != self._last_logged:
            self.errors_log.append(primary)
            self._last_logged = primary
        if len(self.errors_log) > 300:
            self.errors_log = self.errors_log[-200:]

    @property
    def accuracy_pct(self) -> float:
        if self.total_frames == 0:
            return 100.0
        return 100.0 * self.correct_frames / self.total_frames
