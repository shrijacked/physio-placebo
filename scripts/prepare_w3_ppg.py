"""Window sitting-still W3-PPG green pulse. Length comes from windowing.yaml.

    python scripts/prepare_w3_ppg.py --raw-dir data/raw/phase2/w3_ppg
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
import yaml

from physio_placebo.data.w3_ppg import recording_from_ppg, rest_segments
from physio_placebo.data.windows import cut_windows, save_subject_windows
from physio_placebo.provenance import run_metadata


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--raw-dir", required=True)
    parser.add_argument("--out", default="data/processed/w3_ppg")
    args = parser.parse_args()
    cfg = yaml.safe_load(Path("configs/windowing.yaml").read_text())["w3_ppg"]
    window_s = float(cfg["window_s"])
    raw = Path(args.raw_dir)
    out = Path(args.out)
    kept, skipped = [], []
    for path in sorted(raw.glob("*.csv")):
        if path.name == "subject_data.csv":
            continue
        frame = pd.read_csv(path, usecols=["time", "persimmon_ppg_green", "activity"])
        samples = frame["persimmon_ppg_green"].to_numpy(dtype=float)
        if samples.size == 0 or np.all(samples == 0):
            skipped.append({"subject": path.stem, "reason": "green PPG is empty"})
            continue
        spans = rest_segments(frame["time"].to_numpy(dtype=float), frame["activity"].astype(str).to_numpy())
        windows = cut_windows(
            "w3_ppg",
            path.stem,
            [recording_from_ppg(samples, spans)],
            float(cfg["window_s"]),
            float(cfg["stride_s"]),
        )
        if windows.n_windows == 0:
            skipped.append({"subject": path.stem, "reason": f"no {window_s:g} s sitting-still window"})
            continue
        save_subject_windows(windows, out)
        kept.append(path.stem)
    manifest = {
        "dataset": "w3_ppg",
        "kept": kept,
        "skipped": skipped,
        "n_kept": len(kept),
        "note": (
            f"Sitting still only, {window_s:g} s windows. "
            "No stress task. Stress calls are false alarms."
        ),
        **run_metadata({"raw_dir": str(raw)}),
    }
    out.mkdir(parents=True, exist_ok=True)
    (out / "prepare_manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")
    print(json.dumps({"kept": len(kept), "skipped": len(skipped)}))


if __name__ == "__main__":
    main()
