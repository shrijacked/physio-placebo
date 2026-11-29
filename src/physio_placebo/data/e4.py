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


def read_flexible_series(
    path: Path | str, *, fs: float | None = None
) -> tuple[float | None, float, np.ndarray]:
    """Read a one-column series.

    A header is a unix start (greater than 1e8) plus a sample rate on the next
    line. Otherwise every numeric line is a sample and ``fs`` is required.
    """
    lines = [line.strip() for line in Path(path).read_text().splitlines() if line.strip()]
    if len(lines) < 2:
        raise ValueError(f"{path} has no samples")
    first = lines[0].split(",")[0]
    second = lines[1].split(",")[0]
    try:
        start = float(first)
        rate = float(second)
    except ValueError:
        start, rate = None, None
    if start is not None and start > 1e8 and rate is not None and 1.0 <= rate <= 10000:
        values = np.asarray([float(line.split(",")[0]) for line in lines[2:]], dtype=np.float64)
        return start, rate, values
    if fs is None:
        raise ValueError(f"{path} has no sample-rate header")
    values = np.asarray([float(line.split(",")[0]) for line in lines], dtype=np.float64)
    return None, float(fs), values


def read_e4_tags(path: Path | str) -> list[datetime]:
    path = Path(path)
    out = []
    for line in path.read_text().splitlines():
        line = line.strip()
        if not line:
            continue
        out.append(datetime.fromisoformat(line.replace(" ", "T")))
    return out
