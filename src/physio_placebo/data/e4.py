"""Empatica E4 Connect CSV reader.

The first row is the session start in UTC. The second row is the sample rate
in Hz. Later rows are the samples. This is the layout of the PhysioNet
wearable-device-dataset files, and it is not the CogWear layout.
"""

from __future__ import annotations

from datetime import datetime
from pathlib import Path

import numpy as np


def read_e4_series(path: Path | str) -> tuple[datetime, float, np.ndarray]:
    """Return start time, sampling rate, and the 1-D sample vector."""
    path = Path(path)
    lines = path.read_text().splitlines()
    if len(lines) < 3:
        raise ValueError(f"{path} has no samples")
    start = datetime.fromisoformat(lines[0].strip().replace(" ", "T"))
    fs = float(lines[1].strip())
    values = np.asarray([float(line.split(",")[0]) for line in lines[2:] if line.strip()], dtype=np.float64)
    if values.size == 0:
        raise ValueError(f"{path} has no samples")
    return start, fs, values


def read_e4_tags(path: Path | str) -> list[datetime]:
    path = Path(path)
    out = []
    for line in path.read_text().splitlines():
        line = line.strip()
        if not line:
            continue
        out.append(datetime.fromisoformat(line.replace(" ", "T")))
    return out
