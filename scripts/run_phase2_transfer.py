"""Score a new dataset with a frozen WESAD prompt. Exemplars stay on WESAD."""

from __future__ import annotations

import argparse
from pathlib import Path

from physio_placebo.phase2.grid import (
    client_for,
    eval_summary,
    frozen_choice,
    load_phase2_lock,
    load_phase2_spec,
    score_transfer,
)
from physio_placebo.phase2.io import make_run_dir, write_run


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--client", choices=("constant", "vllm"), required=True)
    parser.add_argument("--model", required=True)
    parser.add_argument("--target", required=True)
    parser.add_argument("--channel", default="bvp")
    parser.add_argument("--source-channel", default=None)
    parser.add_argument("--lock", required=True)
    parser.add_argument("--out-dir", required=True)
    parser.add_argument("--source", default="wesad")
    parser.add_argument("--exemplars", default="S2,S8")
    args = parser.parse_args()
    spec = load_phase2_spec()
    lock = load_phase2_lock(Path(args.lock))
    source_channel = args.source_channel or args.channel
    choice = frozen_choice(lock, args.source, args.model, source_channel)
    config = {
        "experiment": "transfer",
        "client": args.client,
        "model": args.model,
        "dataset": args.target,
        "source": args.source,
        "channel": args.channel,
        "source_channel": source_channel,
        "exemplars": args.exemplars.split(","),
        "template_id": choice["template_id"],
        "n_shot": int(choice["n_shot"]),
        "scheme": choice["scheme"],
    }
    rows = score_transfer(
        client_for(args.client, args.model),
        source_dataset=args.source,
        target_dataset=args.target,
        channel=args.channel,
        source_channel=source_channel,
        choice=choice,
        exemplar_subjects=config["exemplars"],
    )
    summary = eval_summary(
        rows,
        percentile=float(spec["abstention_percentile"]),
        n_bins=int(spec["calibration_bins"]),
    )
    dest = make_run_dir("transfer", config, root=Path(args.out_dir))
    write_run(dest, config, rows, extra={"client": args.client, "summary": summary})
    print(dest)


if __name__ == "__main__":
    main()
