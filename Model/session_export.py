"""Session JSON export + summary window (Day 5)."""

from __future__ import annotations

import json
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, List

import cv2
import numpy as np


def mistake_counts(errors_log: list[str]) -> list[tuple[str, int]]:
    return Counter(errors_log).most_common()


def save_session_json(path: Path, payload: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, indent=2), encoding="utf-8")


def show_summary_screen(lines: list[str], title: str = "Session summary") -> None:
    """OpenCV full-screen style summary until any key."""
    h, w = 560, 720
    img = np.zeros((h, w, 3), dtype=np.uint8)
    img[:] = (45, 45, 45)
    y = 40
    for line in lines:
        if len(line) > 72:
            line = line[:69] + "..."
        cv2.putText(
            img,
            line,
            (24, y),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.52,
            (255, 255, 255),
            1,
            cv2.LINE_AA,
        )
        y += 30
        if y > h - 50:
            break
    cv2.putText(
        img,
        "Press any key to close",
        (24, h - 22),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.55,
        (200, 220, 255),
        1,
        cv2.LINE_AA,
    )
    cv2.imshow(title, img)
    cv2.waitKey(0)
    try:
        cv2.destroyWindow(title)
    except cv2.error:
        pass


def utc_timestamp() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")
