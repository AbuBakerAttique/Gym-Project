"""Rep counting state machine (Day 3) — threshold + phase per WORKPLAN.md."""

from __future__ import annotations

from dataclasses import dataclass, field
from enum import Enum, auto


class Exercise(Enum):
    CURL = auto()
    SQUAT = auto()
    PUSHUP = auto()

    @property
    def label(self) -> str:
        return {
            Exercise.CURL: "Bicep curl",
            Exercise.SQUAT: "Squat",
            Exercise.PUSHUP: "Push-up",
        }[self]


class RepPhase(Enum):
    NEED_LOW = auto()
    NEED_HIGH = auto()


@dataclass
class RepCounter:
    """Counts one rep after hitting the low angle, then the high angle (work-plan order)."""

    exercise: Exercise = Exercise.CURL
    phase: RepPhase = RepPhase.NEED_LOW
    total_reps: int = 0
    reps_per_set: int = 10
    set_number: int = 1
    reps_in_set: int = 0

    # Thresholds from work plan (degrees)
    _cfg: dict = field(
        default_factory=lambda: {
            Exercise.CURL: (30.0, 160.0),
            Exercise.SQUAT: (90.0, 160.0),
            Exercise.PUSHUP: (90.0, 160.0),
        },
        repr=False,
    )

    def set_exercise(self, ex: Exercise) -> None:
        if ex != self.exercise:
            self.exercise = ex
            self.phase = RepPhase.NEED_LOW
            self.total_reps = 0
            self.reps_in_set = 0
            self.set_number = 1

    def tracking_angle(
        self, le: float, re: float, lk: float, rk: float
    ) -> float:
        """Single angle to compare against thresholds (mirror-friendly averages)."""
        if self.exercise == Exercise.SQUAT:
            return (lk + rk) * 0.5
        return (le + re) * 0.5

    def update(self, le: float, re: float, lk: float, rk: float) -> bool:
        """Return True when a full rep (low then high) was completed."""
        angle = self.tracking_angle(le, re, lk, rk)
        low_th, high_th = self._cfg[self.exercise]
        counted = False

        if self.phase == RepPhase.NEED_LOW:
            if angle < low_th:
                self.phase = RepPhase.NEED_HIGH
        else:
            if angle > high_th:
                self.total_reps += 1
                self.reps_in_set += 1
                counted = True
                self.phase = RepPhase.NEED_LOW
                if self.reps_in_set >= self.reps_per_set:
                    self.set_number += 1
                    self.reps_in_set = 0

        return counted

    def phase_hint(self) -> str:
        low_th, high_th = self._cfg[self.exercise]
        if self.exercise == Exercise.CURL:
            if self.phase == RepPhase.NEED_LOW:
                return f"Curl up (avg elbow < {low_th:.0f}°)"
            return f"Lower arm (avg elbow > {high_th:.0f}°)"
        if self.exercise == Exercise.SQUAT:
            if self.phase == RepPhase.NEED_LOW:
                return f"Go down (avg knee < {low_th:.0f}°)"
            return f"Stand up (avg knee > {high_th:.0f}°)"
        if self.phase == RepPhase.NEED_LOW:
            return f"Lower chest (avg elbow < {low_th:.0f}°)"
        return f"Push up (avg elbow > {high_th:.0f}°)"
