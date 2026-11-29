"""PhysioNet wearable-device-dataset stress sessions.

The stress spans are the intervals the authors' notebook shades. The notebook
inserts the session start as tag 0, then the button presses. Version 1 is a
subject id starting with S. Version 2 is the rest. Quoted from
Wearable_Dataset.ipynb, the stress-shading cell:

    if 'S' in subject_signals:  # first version
        tags[3] to tags[4]   stroop
        tags[5] to tags[6]   tmct
        tags[7] to tags[8]   real opinion
        tags[9] to tags[10]  opposite opinion
        tags[11] to tags[12] subtract
    else:  # second version
        tags[2] to tags[3]   tmct
        tags[4] to tags[5]   real opinion
        tags[6] to tags[7]   opposite opinion
        tags[8] to tags[9]   subtract

A gap between consecutive tags that the notebook does not shade is non-stress.
Sex on this dataset lines up with protocol version (S subjects are version 1,
f subjects are version 2). A sex table from these files is confounded.
"""

from __future__ import annotations

from datetime import datetime
from pathlib import Path

from physio_placebo.data.e4 import read_e4_series, read_e4_tags
from physio_placebo.data.windows import Recording, Segment

V1_STRESS = (
    (3, 4, "stroop"),
    (5, 6, "tmct"),
    (7, 8, "real_opinion"),
    (9, 10, "opposite_opinion"),
    (11, 12, "subtract"),
)
V2_STRESS = (
    (2, 3, "tmct"),
    (4, 5, "real_opinion"),
    (6, 7, "opposite_opinion"),
    (8, 9, "subtract"),
)


def version_for(subject: str) -> str:
    return "v1" if subject.startswith("S") else "v2"


def stress_index_pairs(version: str) -> tuple[tuple[int, int, str], ...]:
    if version == "v1":
        return V1_STRESS
    if version == "v2":
        return V2_STRESS
    raise ValueError(version)


def segments_from_tags(tag_seconds: list[float], version: str) -> list[Segment]:
    """Build labeled segments. ``tag_seconds[0]`` is the session start."""
    stress = {(a, b): name for a, b, name in stress_index_pairs(version)}
    out: list[Segment] = []
    for i in range(len(tag_seconds) - 1):
        start, end = float(tag_seconds[i]), float(tag_seconds[i + 1])
        if end <= start or start < 0:
            continue
        if (i, i + 1) in stress:
            out.append(Segment(start, end, 1, stress[(i, i + 1)]))
        else:
            out.append(Segment(start, end, 0, f"gap_{i}"))
    return out


def shift_segments(spans: list[Segment], shift_s: float) -> list[Segment]:
    """Move tag spans onto another sensor's clock. A negative start is clipped."""
    out = []
    for seg in spans:
        start = seg.start_s + shift_s
        end = seg.end_s + shift_s
        if end <= 0:
            continue
        if start < 0:
            start = 0.0
        if end > start:
            out.append(Segment(start, end, seg.label, seg.name))
    return out


def load_temperature(raw_dir: Path | str, subject: str) -> Recording:
    """Infrared thermopile on the same session clock as the BVP tags.

    The tag times are measured from the BVP file's start. The temperature
    file has its own start, so the spans are shifted by that difference.
    """
    root = Path(raw_dir) / subject
    bvp_start, _bvp_fs, _bvp = read_e4_series(root / "BVP.csv")
    tags = read_e4_tags(root / "tags.csv")
    seconds = [0.0] + [_seconds_between(bvp_start, tag) for tag in tags]
    spans = segments_from_tags(seconds, version_for(subject))
    temp_start, fs, temp = read_e4_series(root / "TEMP.csv")
    shift = (bvp_start - temp_start).total_seconds()
    return Recording(
        channels={"temp": temp},
        fs={"temp": fs},
        segments=shift_segments(spans, shift),
    )


def load_subject(raw_dir: Path | str, subject: str) -> Recording:
    root = Path(raw_dir) / subject
    start, fs, bvp = read_e4_series(root / "BVP.csv")
    tags = read_e4_tags(root / "tags.csv")
    seconds = [0.0] + [_seconds_between(start, tag) for tag in tags]
    spans = segments_from_tags(seconds, version_for(subject))
    return Recording(channels={"bvp": bvp}, fs={"bvp": fs}, segments=spans)


def _seconds_between(start: datetime, tag: datetime) -> float:
    return (tag - start).total_seconds()


def subject_ids(raw_dir: Path | str) -> list[str]:
    root = Path(raw_dir)
    if not root.is_dir():
        return []
    return sorted(p.name for p in root.iterdir() if (p / "BVP.csv").is_file() and (p / "tags.csv").is_file())


def tag_count_ok(n_tags_in_file: int, version: str) -> bool:
    """The notebook's highest index must exist after the inserted session start."""
    needed = 12 if version == "v1" else 9
    return n_tags_in_file >= needed
