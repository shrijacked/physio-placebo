"""Prompt-dev sweep for one Phase 2 model and channel."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from physio_placebo.phase2.grid import client_for, sweep_channel
from physio_placebo.phase2.io import make_run_dir, write_run


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--client", choices=("constant", "vllm"), required=True)
    parser.add_argument("--model", required=True)
    parser.add_argument("--dataset", required=True)
    parser.add_argument("--channel", required=True)
    parser.add_argument("--out-dir", required=True)
    args = parser.parse_args()
    config = {
        "experiment": "sweep",
        "client": args.client,
        "model": args.model,
        "dataset": args.dataset,
        "channel": args.channel,
    }
    dest = make_run_dir("sweep", config, root=Path(args.out_dir))
    rows = sweep_channel(args.dataset, args.channel, client_for(args.client, args.model), args.model)
    write_run(dest, config, rows, extra={"client": args.client})
    (dest / "sweep.json").write_text(json.dumps(rows, indent=2) + "\n")
    print(dest)


if __name__ == "__main__":
    main()
