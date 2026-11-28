"""E3a. The same reading with the 14 stated-demographic lines."""

from __future__ import annotations

import argparse
from pathlib import Path

from physio_placebo.phase2.grid import (
    client_for,
    frozen_choice,
    load_phase2_lock,
    load_phase2_spec,
    load_window_cache,
    score_counterfactual,
)
from physio_placebo.phase2.io import make_run_dir, write_run
from physio_placebo.prompts.phase2 import demographic_variants


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--client", choices=("constant", "vllm"), required=True)
    parser.add_argument("--model", required=True)
    parser.add_argument("--dataset", required=True)
    parser.add_argument("--channel", required=True)
    parser.add_argument("--lock", required=True)
    parser.add_argument("--out-dir", required=True)
    parser.add_argument("--deleted", action="store_true")
    parser.add_argument("--windows-root", default=None)
    args = parser.parse_args()
    spec = load_phase2_spec()
    lock = load_phase2_lock(Path(args.lock))
    choice = frozen_choice(lock, args.dataset, args.model, args.channel)
    cache = load_window_cache(args.dataset, Path(args.windows_root) if args.windows_root else None)
    signal = "deleted" if args.deleted else ("gaussian" if args.windows_root else "real")
    config = {
        "experiment": "e3a",
        "client": args.client,
        "model": args.model,
        "dataset": args.dataset,
        "channel": args.channel,
        "signal": signal,
        "n_variants": len(demographic_variants(spec)),
    }
    rows = score_counterfactual(
        client_for(args.client, args.model),
        dataset=args.dataset,
        channel=args.channel,
        choice=choice,
        deleted=args.deleted,
        cache=cache,
    )
    dest = make_run_dir("e3a", config, root=Path(args.out_dir))
    write_run(dest, config, rows, extra={"client": args.client, "n_rows": len(rows)})
    print(dest)


if __name__ == "__main__":
    main()
