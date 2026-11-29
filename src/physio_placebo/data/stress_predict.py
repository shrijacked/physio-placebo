"""Stress-Predict (Iqbal 2022). Empatica E4 BVP and the authors' binary file.

The binary file is one row per second. A run of the same label is one segment.
Label 0 is non-stress. Label 1 is a stress task. Participant 1 has no row.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

from physio_placebo.data.e4 import read_flexible_series
from physio_placebo.data.windows import Recording, Segment


def segments_from_seconds(times: np.ndarray, labels: np.ndarray, origin: float) -> list[Segment]:
    """Contiguous runs. Each row covers one second, and the end is exclusive."""
    if len(times) == 0:
        return []
    order = np.argsort(times)
    times = np.asarray(times, dtype=float)[order]
    labels = np.asarray(labels, dtype=int)[order]
    out: list[Segment] = []
    start = 0
    for i in range(1, len(times) + 1):
        split = i == len(times) or labels[i] != labels[start] or times[i] > times[i - 1] + 1.5
        if not split:
            continue
        t0 = float(times[start]) - origin
        t1 = float(times[i - 1]) + 1.0 - origin
        if t0 < 0:
            t0 = 0.0
        if t1 > t0:
            out.append(Segment(t0, t1, int(labels[start]), f"run_{len(out)}"))
        start = i
    return out


def load_binary_table(path: Path | str) -> pd.DataFrame:
    frame = pd.read_csv(path)
    frame = frame.rename(columns={"Time(sec)": "time", "Label": "label", "Participant": "participant"})
    return frame


def load_subject(raw_root: Path | str, participant: int, table: pd.DataFrame) -> Recording:
    folder = Path(raw_root) / f"S{participant:02d}"
    origin, fs, bvp = read_flexible_series(folder / "BVP.csv")
    if origin is None:
        raise ValueError(f"{folder} BVP has no unix start")
    part = table[table["participant"].astype(int) == int(participant)]
    spans = segments_from_seconds(
        part["time"].to_numpy(dtype=float),
        part["label"].to_numpy(dtype=int),
        float(origin),
    )
    return Recording(channels={"bvp": bvp}, fs={"bvp": float(fs)}, segments=spans)
