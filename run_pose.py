#!/usr/bin/env python3
"""Run the gym tracker from the repository root (Model package)."""

from __future__ import annotations

import runpy

if __name__ == "__main__":
    runpy.run_module("Model.pose_detector", run_name="__main__")
