"""W3-PPG sitting-still windows. Zenodo 24496086, CC BY-NC 4.0.

There is no stress task. Sitting still is labeled non-stress, so a stress
call is a false alarm. Fitzpatrick type and sex are in subject_data.csv.
"""

from __future__ import annotations

import numpy as np

from physio_placebo.data.windows import Recording, Segment

PPG_FS = 128.0
REST_ACTIVITY = "still"


def rest_segments(times: np.ndarray, activities: np.ndarray) -> list[Segment]:
    """Contiguous sitting-still runs. ``times`` are seconds from the file start."""
    if len(times) == 0:
        return []
    out: list[Segment] = []
    start = 0
    for i in range(1, len(activities) + 1):
        if i == len(activities) or activities[i] != activities[start]:
            if activities[start] == REST_ACTIVITY:
                t0 = float(times[start])
                t1 = float(times[i - 1])
                if t1 > t0:
                    out.append(Segment(t0, t1, 0, "still"))
            start = i
    return out


def recording_from_ppg(samples: np.ndarray, segments: list[Segment]) -> Recording:
    return Recording(
        channels={"ppg": np.asarray(samples, dtype=np.float64)},
        fs={"ppg": PPG_FS},
        segments=segments,
    )
