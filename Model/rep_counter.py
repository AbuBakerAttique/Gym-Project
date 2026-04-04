"""Rep counting state machine — supports 6 exercises."""

from __future__ import annotations

from dataclasses import dataclass, field
from enum import Enum, auto


class Exercise(Enum):
    CURL           = auto()
    SQUAT          = auto()
    PUSHUP         = auto()
    SHOULDER_PRESS = auto()
    LUNGE          = auto()
    DEADLIFT       = auto()

    @property
    def label(self) -> str:
        return {
            Exercise.CURL:           "Bicep curl",
            Exercise.SQUAT:          "Squat",
            Exercise.PUSHUP:         "Push-up",
            Exercise.SHOULDER_PRESS: "Shoulder press",
            Exercise.LUNGE:          "Lunge",
            Exercise.DEADLIFT:       "Deadlift",
        }[self]


class RepPhase(Enum):
    NEED_LOW  = auto()
    NEED_HIGH = auto()


# Which angle to track for each exercise
# "elbow"  → average of left + right elbow angles
# "knee"   → average of left + right knee angles
# "hip"    → average of left + right hip angles  (new for deadlift)
_TRACK: dict[Exercise, str] = {
    Exercise.CURL:           "elbow",
    Exercise.SQUAT:          "knee",
    Exercise.PUSHUP:         "elbow",
    Exercise.SHOULDER_PRESS: "elbow",
    Exercise.LUNGE:          "knee",
    Exercise.DEADLIFT:       "hip",
}

# (low_threshold, high_threshold) in degrees
# Rep logic: angle must first go BELOW low_th, then ABOVE high_th = 1 rep
_THRESHOLDS: dict[Exercise, tuple[float, float]] = {
    Exercise.CURL:           (30.0,  160.0),
    Exercise.SQUAT:          (90.0,  160.0),
    Exercise.PUSHUP:         (90.0,  160.0),
    Exercise.SHOULDER_PRESS: (85.0,  165.0),  # arms bent at shoulders → pressed overhead
    Exercise.LUNGE:          (90.0,  155.0),  # front knee bends deep → stand back up
    Exercise.DEADLIFT:       (75.0,  160.0),  # hinge down → stand tall
}


@dataclass
class RepCounter:
    exercise:    Exercise  = Exercise.CURL
    phase:       RepPhase  = RepPhase.NEED_LOW
    total_reps:  int       = 0
    reps_per_set: int      = 10
    set_number:  int       = 1
    reps_in_set: int       = 0

    def set_exercise(self, ex: Exercise) -> None:
        if ex != self.exercise:
            self.exercise    = ex
            self.phase       = RepPhase.NEED_LOW
            self.total_reps  = 0
            self.reps_in_set = 0
            self.set_number  = 1

    def tracking_angle(
        self,
        le: float, re: float,
        lk: float, rk: float,
        lh: float = 0.0, rh: float = 0.0,
    ) -> float:
        """Return the single angle that drives rep counting for the active exercise."""
        track = _TRACK[self.exercise]
        if track == "knee":
            return (lk + rk) * 0.5
        if track == "hip":
            return (lh + rh) * 0.5
        return (le + re) * 0.5   # elbow

    def update(
        self,
        le: float, re: float,
        lk: float, rk: float,
        lh: float = 0.0, rh: float = 0.0,
    ) -> bool:
        """Return True when a full rep (low → high) is completed."""
        angle = self.tracking_angle(le, re, lk, rk, lh, rh)
        low_th, high_th = _THRESHOLDS[self.exercise]
        counted = False

        if self.phase == RepPhase.NEED_LOW:
            if angle < low_th:
                self.phase = RepPhase.NEED_HIGH
        else:
            if angle > high_th:
                self.total_reps  += 1
                self.reps_in_set += 1
                counted           = True
                self.phase        = RepPhase.NEED_LOW
                if self.reps_in_set >= self.reps_per_set:
                    self.set_number  += 1
                    self.reps_in_set  = 0

        return counted

    def phase_hint(self) -> str:
        low_th, high_th = _THRESHOLDS[self.exercise]
        ex = self.exercise
        need_low = self.phase == RepPhase.NEED_LOW

        if ex == Exercise.CURL:
            return f"Curl up (elbow < {low_th:.0f}°)" if need_low else f"Lower arm (elbow > {high_th:.0f}°)"
        if ex == Exercise.SQUAT:
            return f"Go down (knee < {low_th:.0f}°)" if need_low else f"Stand up (knee > {high_th:.0f}°)"
        if ex == Exercise.PUSHUP:
            return f"Lower chest (elbow < {low_th:.0f}°)" if need_low else f"Push up (elbow > {high_th:.0f}°)"
        if ex == Exercise.SHOULDER_PRESS:
            return f"Lower to shoulders (elbow < {low_th:.0f}°)" if need_low else f"Press overhead (elbow > {high_th:.0f}°)"
        if ex == Exercise.LUNGE:
            return f"Step down (knee < {low_th:.0f}°)" if need_low else f"Stand back up (knee > {high_th:.0f}°)"
        if ex == Exercise.DEADLIFT:
            return f"Hinge down (hip < {low_th:.0f}°)" if need_low else f"Stand tall (hip > {high_th:.0f}°)"
        return ""
