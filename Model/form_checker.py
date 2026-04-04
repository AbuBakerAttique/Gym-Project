"""Exercise-specific form rules and session accuracy (Day 4)."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, List, Tuple

from .angle_utils import calculate_angle
from .rep_counter import Exercise


# ── thresholds ────────────────────────────────────────────────────────────────
# Bicep curl
ELBOW_SHOULDER_MAX_X  = 0.14    # elbow drift from shoulder (normalized x)

# Squat
BACK_MIN_HIP_ANGLE    = 158.0   # hip angle below this = rounded back
KNEE_OVER_FOOT_MAX_X  = 0.14    # knee drift past foot
SQUAT_KNEE_DEEP_MIN   = 95.0    # avg knee angle: not deep enough if above this...
SQUAT_KNEE_DEEP_MAX   = 145.0   # ...and below this

# Push-up
PUSHUP_BODY_LINE_MIN  = 155.0   # shoulder-hip-ankle angle for straight body

# Shoulder press
PRESS_BACK_MIN_HIP    = 150.0   # don't arch lower back while pressing overhead
PRESS_ELBOW_FLARE_MAX = 0.22    # elbow should stay roughly under wrist

# Lunge
LUNGE_KNEE_FOOT_MAX_X = 0.18    # front knee over foot limit
LUNGE_BACK_MIN_HIP    = 150.0   # torso stays upright

# Deadlift
DL_BACK_ROUND_MAX     = 155.0   # shoulder-hip angle: above this = back rounds at bottom
DL_KNEE_BEND_MIN      = 130.0   # knees should stay slightly bent throughout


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

    # ── Bicep curl ────────────────────────────────────────────────────────────
    if exercise == Exercise.CURL:
        lx = abs(float(landmarks[11].x) - float(landmarks[13].x))
        rx = abs(float(landmarks[12].x) - float(landmarks[14].x))
        if max(lx, rx) > ELBOW_SHOULDER_MAX_X:
            warnings.append("Keep elbows in!")

    # ── Squat ─────────────────────────────────────────────────────────────────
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

    # ── Push-up ───────────────────────────────────────────────────────────────
    elif exercise == Exercise.PUSHUP:
        l_line = calculate_angle(landmarks[11], landmarks[23], landmarks[27])
        r_line = calculate_angle(landmarks[12], landmarks[24], landmarks[28])
        if min(l_line, r_line) < PUSHUP_BODY_LINE_MIN:
            warnings.append("Keep body in a straight line!")

    # ── Shoulder press ────────────────────────────────────────────────────────
    elif exercise == Exercise.SHOULDER_PRESS:
        # Don't arch the lower back when pressing overhead
        if min(lh, rh) < PRESS_BACK_MIN_HIP:
            warnings.append("Don't arch your back!")
        # Elbows should track under the wrists, not flare outward
        l_flare = abs(float(landmarks[13].x) - float(landmarks[15].x))
        r_flare = abs(float(landmarks[14].x) - float(landmarks[16].x))
        if max(l_flare, r_flare) > PRESS_ELBOW_FLARE_MAX:
            warnings.append("Keep elbows under wrists!")

    # ── Lunge ─────────────────────────────────────────────────────────────────
    elif exercise == Exercise.LUNGE:
        # Torso should stay upright
        if min(lh, rh) < LUNGE_BACK_MIN_HIP:
            warnings.append("Keep your torso upright!")
        # Front knee shouldn't cave inward past the foot
        lf = abs(float(landmarks[25].x) - float(landmarks[27].x))
        rf = abs(float(landmarks[26].x) - float(landmarks[28].x))
        if max(lf, rf) > LUNGE_KNEE_FOOT_MAX_X:
            warnings.append("Front knee over foot!")

    # ── Deadlift ──────────────────────────────────────────────────────────────
    elif exercise == Exercise.DEADLIFT:
        # At the bottom of the lift, back shouldn't round (shoulder-hip angle check)
        l_back = calculate_angle(landmarks[11], landmarks[23], landmarks[25])
        r_back = calculate_angle(landmarks[12], landmarks[24], landmarks[26])
        if max(l_back, r_back) > DL_BACK_ROUND_MAX:
            warnings.append("Keep your back flat!")
        # Knees should stay softly bent — never fully locked at top
        avg_k = (lk + rk) * 0.5
        if avg_k > 175.0:
            warnings.append("Soft knees — don't lock out!")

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
