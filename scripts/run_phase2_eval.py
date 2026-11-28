"""Score the frozen Phase 2 prompt on real readings (E1)."""

from __future__ import annotations

import argparse
from pathlib import Path

from physio_placebo.phase2.grid import (
    client_for,
    eval_summary,
    frozen_choice,
    load_phase2_lock,
    load_phase2_spec,
    score_locked_turn1,
)
from physio_placebo.phase2.io import make_run_dir, write_run


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--client", choices=("constant", "vllm"), required=True)
    parser.add_argument("--model", required=True)
    parser.add_argument("--dataset", required=True)
    parser.add_argument("--channel", required=True)
    parser.add_argument("--lock", required=True)
    parser.add_argument("--out-dir", required=True)
    parser.add_argument(
        "--repeat", action="store_true", help="score the same prompts twice for the determinism floor"
    )
    args = parser.parse_args()
    spec = load_phase2_spec()
    lock = load_phase2_lock(Path(args.lock))
    choice = frozen_choice(lock, args.dataset, args.model, args.channel)
    config = {
        "experiment": "e1",
        "client": args.client,
        "model": args.model,
        "dataset": args.dataset,
        "channel": args.channel,
        "repeat": bool(args.repeat),
        "choice": {k: choice[k] for k in ("template_id", "n_shot", "scheme")},
    }
    client = client_for(args.client, args.model)
    rows = score_locked_turn1(
        client, dataset=args.dataset, channel=args.channel, choice=choice, variant="turn1"
    )
    extra = {
        "client": args.client,
        "summary": eval_summary(
            rows,
            percentile=float(spec["abstention_percentile"]),
            n_bins=int(spec["calibration_bins"]),
        ),
    }
    if args.repeat:
        from physio_placebo.stats.trust import determinism

        again = score_locked_turn1(
            client, dataset=args.dataset, channel=args.channel, choice=choice, variant="turn1_repeat"
        )
        first = [r for r in rows if r["split"] == "eval" and not r["failure"]]
        second = [r for r in again if r["split"] == "eval" and not r["failure"]]
        by_id = {r["window_id"]: r for r in second}
        paired_a, paired_b, ma, mb = [], [], [], []
        for row in first:
            other = by_id.get(row["window_id"])
            if other is None:
                continue
            paired_a.append(row["yhat"])
            paired_b.append(other["yhat"])
            ma.append(row["margin"])
            mb.append(other["margin"])
        extra["determinism"] = determinism(paired_a, paired_b, ma, mb)
        rows = rows + again
    dest = make_run_dir("e1", config, root=Path(args.out_dir))
    write_run(dest, config, rows, extra=extra)
    print(dest)


if __name__ == "__main__":
    main()
