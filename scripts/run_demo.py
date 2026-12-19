#!/usr/bin/env python3
"""Run the included one-day demo."""

from __future__ import annotations

import subprocess
import sys
from pathlib import Path


def main() -> None:
    root = Path(__file__).resolve().parents[1]
    cmd = [
        sys.executable,
        str(root / "scripts" / "classify_mat.py"),
        "--input",
        str(root / "examples" / "input" / "20200809_demo.mat"),
        "--checkpoint",
        str(root / "checkpoints" / "cnn2d.pt"),
        "--arch",
        "cnn2d",
        "--output-dir",
        str(root / "examples" / "output"),
        "--device",
        "cpu",
    ]
    subprocess.check_call(cmd)


if __name__ == "__main__":
    main()
