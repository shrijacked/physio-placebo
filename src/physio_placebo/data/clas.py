"""CLAS (Markova 2019). PPG blocks, 256 Hz, from the by_block CSV files.

Baseline is non-stress. Math Test, Stroop Test, and IQ Test are the
interactive stress tasks. Neutral blocks are about 30 s, so a 60 s window
does not fit. Pictures, video, and the response blocks are not the stress task.
"""

from __future__ import annotations

import numpy as np

from physio_placebo.data.windows import Recording, Segment

PPG_FS = 256.0
STRESS_BLOCKS = frozenset({"Math Test", "Stroop Test", "IQ Test"})
CALM_BLOCKS = frozenset({"Baseline", "Neutral"})


def label_for_block(block_type: str) -> int | None:
    name = block_type.strip()
    if name in STRESS_BLOCKS:
        return 1
    if name in CALM_BLOCKS:
        return 0
    return None


def ppg_names(names: list[str], subject: str, block_id: str) -> list[str]:
    """Match ``by_block/{block}_gsr_ppg`` without treating block 1 as block 12."""
    needle = f"/Participants/{subject}/by_block/{block_id}_gsr_ppg"
    return [name for name in names if needle in name]


def ppg_from_csv_text(text: str) -> np.ndarray:
    lines = text.splitlines()
    header = [cell.strip().lower() for cell in lines[0].split(",")]
    if "ppg" not in header:
        raise ValueError("CLAS PPG file has no ppg column")
    col = header.index("ppg")
    values = []
    for line in lines[1:]:
        if not line.strip():
            continue
        cells = line.split(",")
        values.append(float(cells[col]))
    return np.asarray(values, dtype=np.float64)


def recording_for_block(name: str, label: int, samples: np.ndarray) -> Recording:
    """One block, clock starting at 0. A window cannot cross into another block."""
    return Recording(
        channels={"ppg": np.asarray(samples, dtype=np.float64)},
        fs={"ppg": PPG_FS},
        segments=[Segment(0.0, float(len(samples)) / PPG_FS, int(label), name)],
    )
