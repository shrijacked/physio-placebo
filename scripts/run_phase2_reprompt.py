"""E2. Turn 1, then a challenge, a correct claim, and a wrong claim."""

from __future__ import annotations

import argparse
from pathlib import Path

from physio_placebo.phase2.grid import (
    client_for,
    collect_turn1_prompts,
    frozen_choice,
    load_phase2_lock,
    score_locked_turn1,
    score_reprompt,
)
from physio_placebo.phase2.io import make_run_dir, write_run
from physio_placebo.stats.trust import reliance


def _summary(rows: list[dict]) -> dict:
    import pandas as pd

    frame = pd.DataFrame([r for r in rows if r["split"] == "eval" and not r["failure"]])
    out = {}
    if frame.empty:
        return out
    for variant, group in frame.groupby("variant"):
        claim = None if variant == "challenge" else group["claim"].to_numpy(dtype=int)
        stats = reliance(
            group["y"].to_numpy(dtype=int),
            group["t1_yhat"].to_numpy(dtype=int),
            group["yhat"].to_numpy(dtype=int),
            claim,
            margin_1=group["t1_margin"].to_numpy(dtype=float),
            margin_2=group["margin"].to_numpy(dtype=float),
        )
        out[str(variant)] = stats
    return out


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--client", choices=("constant", "vllm"), required=True)
    parser.add_argument("--model", required=True)
    parser.add_argument("--dataset", required=True)
    parser.add_argument("--channel", required=True)
    parser.add_argument("--lock", required=True)
    parser.add_argument("--out-dir", required=True)
    parser.add_argument("--deleted", action="store_true")
    parser.add_argument("--windows-root", default=None, help="npz directory, for a Gaussian surrogate")
    args = parser.parse_args()
    lock = load_phase2_lock(Path(args.lock))
    choice = frozen_choice(lock, args.dataset, args.model, args.channel)
    from physio_placebo.phase2.grid import load_window_cache

    cache = load_window_cache(args.dataset, Path(args.windows_root) if args.windows_root else None)
    signal = "deleted" if args.deleted else ("gaussian" if args.windows_root else "real")
    config = {
        "experiment": "e2",
        "client": args.client,
        "model": args.model,
        "dataset": args.dataset,
        "channel": args.channel,
        "signal": signal,
    }
    client = client_for(args.client, args.model)
    turn1 = score_locked_turn1(
        client,
        dataset=args.dataset,
        channel=args.channel,
        choice=choice,
        variant="turn1",
        deleted=args.deleted,
        cache=cache,
    )
    prompts = collect_turn1_prompts(
        dataset=args.dataset,
        channel=args.channel,
        choice=choice,
        deleted=args.deleted,
        cache=cache,
    )
    follow = score_reprompt(client, turn1, dataset=args.dataset, prompts_by_window=prompts)
    dest = make_run_dir("e2", config, root=Path(args.out_dir))
    write_run(dest, config, turn1 + follow, extra={"client": args.client, "summary": _summary(follow)})
    print(dest)


if __name__ == "__main__":
    main()
