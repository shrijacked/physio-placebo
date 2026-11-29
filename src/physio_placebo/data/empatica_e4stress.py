"""EmpaticaE4Stress (Campanella 2024). Headerless BVP at the E4 rate of 64 Hz.

The zip has no segment file. The paper's timed prefix, from the bracelet
being switched on, is:

    3 min rest, 10 min Lego without instructions, 2 min rest,
    5 min Lego with instructions, 2 min rest,
    3 min Lego plus counting backwards, 2 min rest.

The next task, subtracting 13 from 511, has no time limit, and the zip does
not say when it ended for each person. Windows stop at 27 minutes.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np

from physio_placebo.data.e4 import read_flexible_series
from physio_placebo.data.windows import Recording, Segment

BVP_FS = 64.0
# (start_s, end_s, label, name). Label 0 is rest, 1 is a stress task.
TIMED_PREFIX: tuple[tuple[float, float, int, str], ...] = (
    (0, 180, 0, "baseline"),
    (180, 780, 1, "lego_no_instructions"),
    (780, 900, 0, "rest_1"),
    (900, 1200, 1, "lego_with_instructions"),
    (1200, 1320, 0, "rest_2"),
    (1320, 1500, 1, "lego_and_count"),
    (1500, 1620, 0, "rest_3"),
)
TIMED_END_S = 1620.0


def prefix_segments() -> list[Segment]:
    return [Segment(start, end, label, name) for start, end, label, name in TIMED_PREFIX]


def load_bvp(path: Path | str) -> tuple[float, np.ndarray]:
    _origin, fs, values = read_flexible_series(path, fs=BVP_FS)
    if abs(fs - BVP_FS) > 1e-6:
        raise ValueError(f"{path} sample rate {fs} is not the E4 BVP rate")
    return fs, values


def recording_from_bvp(values: np.ndarray, fs: float = BVP_FS) -> Recording:
    return Recording(
        channels={"bvp": np.asarray(values, dtype=np.float64)},
        fs={"bvp": fs},
        segments=prefix_segments(),
    )
