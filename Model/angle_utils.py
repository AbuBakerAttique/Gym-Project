"""Joint angle helpers for pose landmarks (Day 2)."""

from __future__ import annotations

from typing import Protocol

import numpy as np


class _XY(Protocol):
    x: float
    y: float


def calculate_angle(a: _XY, b: _XY, c: _XY) -> float:
    """Return the interior angle at point ``b`` (degrees) for joints ``a``–``b``–``c``.

    Uses the angle between vectors (a - b) and (c - b) via ``numpy.arctan2``.
    """
    ba = np.array([float(a.x) - float(b.x), float(a.y) - float(b.y)], dtype=np.float64)
    bc = np.array([float(c.x) - float(b.x), float(c.y) - float(b.y)], dtype=np.float64)

    ang_ba = np.arctan2(ba[1], ba[0])
    ang_bc = np.arctan2(bc[1], bc[0])
    diff = np.abs(ang_ba - ang_bc)
    diff = np.minimum(diff, 2 * np.pi - diff)
    return float(np.degrees(diff))
