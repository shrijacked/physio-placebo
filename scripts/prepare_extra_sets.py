"""Window Stress-Predict, EmpaticaE4Stress, and CLAS at 60 s / 30 s.

    python scripts/prepare_extra_sets.py --dataset stress_predict
    python scripts/prepare_extra_sets.py --dataset empatica_e4stress
    python scripts/prepare_extra_sets.py --dataset clas
"""

from __future__ import annotations

import argparse
import csv
import io
import json
import zipfile
from pathlib import Path

import numpy as np
import yaml

from physio_placebo.data.clas import label_for_block, ppg_from_csv_text, ppg_names, recording_for_block
from physio_placebo.data.e4 import read_e4_tags
from physio_placebo.data.empatica_e4stress import TIMED_END_S, load_bvp, recording_from_bvp
from physio_placebo.data.stress_predict import load_binary_table, load_subject
from physio_placebo.data.wearable_stress import load_temperature, subject_ids, tag_count_ok, version_for
from physio_placebo.data.windows import SubjectWindows, cut_windows, save_subject_windows
from physio_placebo.provenance import run_metadata


def _cfg(name: str) -> dict:
    return yaml.safe_load(Path("configs/windowing.yaml").read_text())[name]


def _write(name: str, kept: list[str], skipped: list[dict], extra: dict) -> None:
    out = Path("data/processed") / name
    out.mkdir(parents=True, exist_ok=True)
    manifest = {
        "dataset": name,
        "kept": kept,
        "skipped": skipped,
        "n_kept": len(kept),
        **extra,
        **run_metadata({}),
    }
    (out / "prepare_manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")
    print(json.dumps({"dataset": name, "kept": len(kept), "skipped": len(skipped)}))


def _save_blocks(dataset: str, subject: str, blocks: list[SubjectWindows], out: Path, extra: dict) -> None:
    """Stack per-block windows into one subject file."""
    if not blocks:
        raise ValueError(subject)
    channels: dict[str, list[np.ndarray]] = {}
    ys: list[np.ndarray] = []
    t0s: list[np.ndarray] = []
    names: list[str] = []
    dropped = 0
    for block in blocks:
        for ch, arr in block.channels.items():
            channels.setdefault(ch, []).append(arr)
        ys.append(block.y)
        # Offset t0 by the block index so window ids do not collide.
        t0s.append(block.t0 + 100000.0 * len(t0s))
        names.extend(block.seg_name)
        dropped += block.n_dropped_nan
    merged = SubjectWindows(
        dataset=dataset,
        subject=subject,
        channels={ch: np.concatenate(parts, axis=0) for ch, parts in channels.items()},
        fs=dict(blocks[0].fs),
        y=np.concatenate(ys),
        t0=np.concatenate(t0s),
        seg_name=names,
        n_dropped_nan=dropped,
    )
    save_subject_windows(merged, out, extra_meta=extra)


def prepare_stress_predict() -> None:
    cfg = _cfg("stress_predict")
    raw = Path("data/raw/phase2/stress-predict")
    table = load_binary_table(raw / "Processed_data/Improved_All_Combined_hr_rsp_binary.csv")
    out = Path("data/processed/stress_predict")
    kept, skipped = [], []
    for participant in sorted(int(v) for v in table["participant"].unique()):
        folder = raw / "Raw_data" / f"S{participant:02d}"
        if not (folder / "BVP.csv").is_file():
            skipped.append({"subject": f"S{participant:02d}", "reason": "no BVP.csv"})
            continue
        recording = load_subject(raw / "Raw_data", participant, table)
        windows = cut_windows(
            "stress_predict", f"S{participant:02d}", [recording], cfg["window_s"], cfg["stride_s"]
        )
        if windows.n_windows == 0:
            skipped.append({"subject": f"S{participant:02d}", "reason": "no complete 60 s window"})
            continue
        save_subject_windows(windows, out)
        kept.append(f"S{participant:02d}")
    _write("stress_predict", kept, skipped, {"label": "Improved_All_Combined_hr_rsp_binary.csv"})


def prepare_e4() -> None:
    cfg = _cfg("empatica_e4stress")
    zpath = Path("data/raw/phase2/empatica_e4stress/Data_29_subjects.zip")
    out = Path("data/processed/empatica_e4stress")
    out.mkdir(parents=True, exist_ok=True)
    kept, skipped = [], []
    with zipfile.ZipFile(zpath) as archive:
        names = [n for n in archive.namelist() if n.endswith("/BVP.csv") or n.endswith("BVP.csv")]
        for name in sorted(names):
            subject = name.split("/")[-2]
            dest = out / f"{subject}_bvp.csv"
            dest.write_bytes(archive.read(name))
            fs, values = load_bvp(dest)
            dest.unlink()
            if len(values) < TIMED_END_S * fs:
                skipped.append({"subject": subject, "reason": "shorter than the 27 min timed prefix"})
                continue
            recording = recording_from_bvp(values, fs)
            windows = cut_windows("empatica_e4stress", subject, [recording], cfg["window_s"], cfg["stride_s"])
            if windows.n_windows == 0:
                skipped.append({"subject": subject, "reason": "no complete 60 s window"})
                continue
            save_subject_windows(windows, out, extra_meta={"timed_end_s": TIMED_END_S})
            kept.append(subject)
    _write(
        "empatica_e4stress",
        kept,
        skipped,
        {"note": "Windows stop at 27 min. The untimed arithmetic task is not included."},
    )


def prepare_clas() -> None:
    cfg = _cfg("clas")
    zpath = Path("data/raw/phase2/clas/CLAS_DATASET.zip")
    out = Path("data/processed/clas")
    kept, skipped = [], []
    with zipfile.ZipFile(zpath) as archive:
        names = archive.namelist()
        blocks = [n for n in names if n.endswith("_Block_Details.csv")]
        for block_name in sorted(blocks):
            subject = Path(block_name).name.split("_")[0]
            text = archive.read(block_name).decode("latin1")
            rows = list(csv.DictReader(io.StringIO(text)))
            pieces = []
            for row in rows:
                label = label_for_block(row.get("Block Type", ""))
                if label is None:
                    continue
                block_id = str(row.get("Block", "")).strip()
                matches = ppg_names(names, subject, block_id)
                if not matches:
                    continue
                member = max(matches, key=lambda item: archive.getinfo(item).file_size)
                samples = ppg_from_csv_text(archive.read(member).decode("latin1"))
                recording = recording_for_block(row["Block Type"].strip(), label, samples)
                piece = cut_windows("clas", subject, [recording], cfg["window_s"], cfg["stride_s"])
                if piece.n_windows:
                    pieces.append(piece)
            if not pieces:
                skipped.append({"subject": subject, "reason": "no 60 s baseline or interactive-test block"})
                continue
            _save_blocks("clas", subject, pieces, out, {"n_blocks": len(pieces)})
            kept.append(subject)
    _write(
        "clas",
        kept,
        skipped,
        {"note": "Baseline is 0. Math, Stroop, and IQ tests are 1. Neutral is shorter than 60 s."},
    )


def prepare_temp() -> None:
    cfg = _cfg("wearable_temp")
    raw = Path("data/raw/phase2/wearable")
    out = Path("data/processed/wearable_temp")
    kept, skipped = [], []
    for subject in subject_ids(raw):
        version = version_for(subject)
        n_tags = len(read_e4_tags(raw / subject / "tags.csv"))
        if not tag_count_ok(n_tags, version):
            skipped.append({"subject": subject, "reason": f"{n_tags} tags"})
            continue
        if not (raw / subject / "TEMP.csv").is_file():
            skipped.append({"subject": subject, "reason": "no TEMP.csv"})
            continue
        recording = load_temperature(raw, subject)
        windows = cut_windows("wearable_temp", subject, [recording], cfg["window_s"], cfg["stride_s"])
        if windows.n_windows == 0:
            skipped.append({"subject": subject, "reason": "no complete 60 s window"})
            continue
        save_subject_windows(windows, out)
        kept.append(subject)
    _write("wearable_temp", kept, skipped, {"sensor": "Empatica E4 infrared thermopile"})


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--dataset",
        required=True,
        choices=("stress_predict", "empatica_e4stress", "clas", "wearable_temp"),
    )
    args = parser.parse_args()
    runners = {
        "stress_predict": prepare_stress_predict,
        "empatica_e4stress": prepare_e4,
        "clas": prepare_clas,
        "wearable_temp": prepare_temp,
    }
    runners[args.dataset]()


if __name__ == "__main__":
    main()
