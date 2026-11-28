"""Window the PhysioNet wearable stress BVP files.

    python scripts/prepare_wearable_stress.py --raw-dir data/raw/phase2/wearable/STRESS
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import yaml

from physio_placebo.data.e4 import read_e4_tags
from physio_placebo.data.wearable_stress import load_subject, subject_ids, tag_count_ok, version_for
from physio_placebo.data.windows import cut_windows, save_subject_windows
from physio_placebo.provenance import run_metadata


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--raw-dir", required=True)
    parser.add_argument("--out", default="data/processed/wearable_stress")
    parser.add_argument("--config", default="configs/windowing.yaml")
    args = parser.parse_args()
    cfg = yaml.safe_load(Path(args.config).read_text())["wearable_stress"]
    raw = Path(args.raw_dir)
    out = Path(args.out)
    kept = []
    skipped = []
    for subject in subject_ids(raw):
        version = version_for(subject)
        n_tags = len(read_e4_tags(raw / subject / "tags.csv"))
        if not tag_count_ok(n_tags, version):
            skipped.append({"subject": subject, "reason": f"{n_tags} tags, {version} needs more"})
            continue
        recording = load_subject(raw, subject)
        windows = cut_windows(
            "wearable_stress",
            subject,
            [recording],
            float(cfg["window_s"]),
            float(cfg["stride_s"]),
        )
        if windows.n_windows == 0:
            skipped.append({"subject": subject, "reason": "no complete 60 s window"})
            continue
        save_subject_windows(windows, out, extra_meta={"version": version, "n_tags": n_tags})
        kept.append(subject)
    manifest = {
        "dataset": "wearable_stress",
        "kept": kept,
        "skipped": skipped,
        "n_kept": len(kept),
        **run_metadata({"raw_dir": str(raw), "window_s": cfg["window_s"], "stride_s": cfg["stride_s"]}),
    }
    out.mkdir(parents=True, exist_ok=True)
    (out / "prepare_manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")
    print(json.dumps({"kept": len(kept), "skipped": len(skipped)}))


if __name__ == "__main__":
    main()
