"""Freeze one winner per model, dataset, and channel.

A constant-client sweep cannot write the official lock file.
"""

from __future__ import annotations

import argparse
import json
from collections import defaultdict
from pathlib import Path

from physio_placebo.phase2.grid import pick_phase2_winner, write_lock


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--sweep", action="append", required=True, help="sweep.json from run_phase2_sweep.py")
    parser.add_argument("--client", required=True)
    parser.add_argument("--out", required=True)
    args = parser.parse_args()
    grouped: dict[tuple, list] = defaultdict(list)
    for path in args.sweep:
        rows = json.loads(Path(path).read_text())
        for row in rows:
            grouped[(row["dataset"], row["model"], row["channel"])].append(row)
    winners = [pick_phase2_winner(rows) for _key, rows in sorted(grouped.items())]
    dest = Path(args.out)
    write_lock(winners, dest, sweep_client=args.client, source=",".join(args.sweep))
    print(dest)


if __name__ == "__main__":
    main()
