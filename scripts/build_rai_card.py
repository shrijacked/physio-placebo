"""Build the responsible-AI card from saved Phase 2 runs.

    python scripts/build_rai_card.py --not-run results/phase2/not_run.json
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from physio_placebo.paths import REPO_ROOT
from physio_placebo.provenance import utc_stamp
from physio_placebo.report.rai_card import build, write_figures


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--not-run", default="results/phase2/not_run.json")
    parser.add_argument("--out", default=None)
    args = parser.parse_args()
    not_run = {}
    path = Path(args.not_run)
    if path.is_file():
        not_run = json.loads(path.read_text())
    text, runs = build(REPO_ROOT, not_run=not_run)
    dest = Path(args.out) if args.out else REPO_ROOT / "results" / "phase2" / "rai_card" / utc_stamp()
    dest.mkdir(parents=True, exist_ok=False)
    (dest / "card.md").write_text(text)
    write_figures(runs, dest)
    print(dest)


if __name__ == "__main__":
    main()
