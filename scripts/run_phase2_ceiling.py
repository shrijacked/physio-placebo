"""Input-matched logistic regression for one channel and scheme."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from physio_placebo.phase2.ceiling import channel_ceiling
from physio_placebo.phase2.io import make_run_dir, write_run


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--dataset", required=True)
    parser.add_argument("--channel", required=True)
    parser.add_argument("--scheme", required=True)
    parser.add_argument("--n-perm", type=int, default=1000)
    parser.add_argument("--out-dir", required=True)
    args = parser.parse_args()
    config = {
        "experiment": "ceiling",
        "dataset": args.dataset,
        "channel": args.channel,
        "scheme": args.scheme,
        "n_perm": args.n_perm,
    }
    result = channel_ceiling(args.dataset, args.scheme, args.channel, n_perm=args.n_perm)
    dest = make_run_dir("ceiling", config, root=Path(args.out_dir))
    write_run(dest, config, [], extra={"ceiling": result})
    (dest / "ceiling.json").write_text(json.dumps(result, indent=2) + "\n")
    print(dest)


if __name__ == "__main__":
    main()
