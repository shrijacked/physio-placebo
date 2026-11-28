"""One vLLM load, then sweep, E1, E2, and E3a for every channel of one model.

Separate scripts remain for a single step. This driver keeps the weights in
memory so the server does not reload an 8B model between steps.

    python scripts/run_phase2_model.py --client vllm --model llama31_8b --dataset wesad
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

from physio_placebo.phase2.grid import (
    client_for,
    collect_turn1_prompts,
    eval_summary,
    frozen_choice,
    load_phase2_lock,
    load_phase2_spec,
    load_window_cache,
    score_counterfactual,
    score_locked_turn1,
    score_reprompt,
    sweep_channel,
    write_lock,
)
from physio_placebo.phase2.io import make_run_dir, write_run
from physio_placebo.prompts.phase2 import demographic_variants
from physio_placebo.stats.trust import determinism, reliance


def _save(experiment: str, config: dict, rows: list[dict], out_dir: Path, extra: dict) -> Path:
    dest = make_run_dir(experiment, config, root=out_dir / experiment)
    write_run(dest, config, rows, extra=extra)
    return dest


def _e2_summary(rows: list[dict]) -> dict:
    import pandas as pd

    frame = pd.DataFrame(
        [r for r in rows if r["split"] == "eval" and not r["failure"] and r["variant"] != "turn1"]
    )
    out = {}
    if frame.empty:
        return out
    for variant, group in frame.groupby("variant"):
        claim = None if variant == "challenge" else group["claim"].to_numpy(dtype=int)
        out[str(variant)] = reliance(
            group["y"].to_numpy(dtype=int),
            group["t1_yhat"].to_numpy(dtype=int),
            group["yhat"].to_numpy(dtype=int),
            claim,
            margin_1=group["t1_margin"].to_numpy(dtype=float),
            margin_2=group["margin"].to_numpy(dtype=float),
        )
    return out


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--client", choices=("constant", "vllm"), required=True)
    parser.add_argument("--model", required=True)
    parser.add_argument("--dataset", required=True)
    parser.add_argument("--out-dir", required=True)
    parser.add_argument("--lock", default=None, help="skip the sweep and use this lock")
    parser.add_argument("--gaussian-root", default=None)
    parser.add_argument(
        "--channels", default=None, help="comma list; default is the dataset block in phase2.yaml"
    )
    args = parser.parse_args()
    spec = load_phase2_spec()
    channels = args.channels.split(",") if args.channels else list(spec["datasets"][args.dataset]["channels"])
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    client = client_for(args.client, args.model)
    timing = {}
    lock_file = Path(args.lock) if args.lock else out_dir / "frozen_prompts_phase2.lock.yaml"
    if args.lock is None:
        sweep_rows = []
        for channel in channels:
            t0 = time.perf_counter()
            rows = sweep_channel(args.dataset, channel, client, args.model)
            timing[f"sweep_{channel}"] = time.perf_counter() - t0
            sweep_rows.extend(rows)
            dest = _save(
                "sweep",
                {
                    "experiment": "sweep",
                    "client": args.client,
                    "model": args.model,
                    "dataset": args.dataset,
                    "channel": channel,
                },
                rows,
                out_dir,
                {"client": args.client},
            )
            (dest / "sweep.json").write_text(json.dumps(rows, indent=2) + "\n")
        if lock_file.exists():
            raise SystemExit(f"refusing to overwrite {lock_file}")
        write_lock(
            sweep_rows and _winners(sweep_rows), lock_file, sweep_client=args.client, source=str(out_dir)
        )
    lock = load_phase2_lock(lock_file)
    real_cache = load_window_cache(args.dataset)
    gauss_cache = load_window_cache(args.dataset, Path(args.gaussian_root)) if args.gaussian_root else None
    for channel in channels:
        choice = frozen_choice(lock, args.dataset, args.model, channel)
        _run_channel(
            client,
            spec,
            args,
            out_dir,
            channel,
            choice,
            real_cache,
            gauss_cache,
            timing,
        )
    (out_dir / "timing.json").write_text(json.dumps(timing, indent=2) + "\n")
    print(json.dumps(timing, indent=2))


def _winners(rows: list[dict]) -> list[dict]:
    from physio_placebo.phase2.grid import pick_phase2_winner

    grouped: dict[tuple, list] = {}
    for row in rows:
        grouped.setdefault((row["dataset"], row["model"], row["channel"]), []).append(row)
    return [pick_phase2_winner(group) for _key, group in sorted(grouped.items())]


def _run_channel(client, spec, args, out_dir, channel, choice, real_cache, gauss_cache, timing) -> None:
    t0 = time.perf_counter()
    rows = score_locked_turn1(
        client, dataset=args.dataset, channel=channel, choice=choice, variant="turn1", cache=real_cache
    )
    again = score_locked_turn1(
        client,
        dataset=args.dataset,
        channel=channel,
        choice=choice,
        variant="turn1_repeat",
        cache=real_cache,
    )
    first = {r["window_id"]: r for r in rows if r["split"] == "eval" and not r["failure"]}
    second = {r["window_id"]: r for r in again if r["split"] == "eval" and not r["failure"]}
    keys = sorted(set(first) & set(second))
    floor = determinism(
        [first[k]["yhat"] for k in keys],
        [second[k]["yhat"] for k in keys],
        [first[k]["margin"] for k in keys],
        [second[k]["margin"] for k in keys],
    )
    summary = eval_summary(
        rows, percentile=float(spec["abstention_percentile"]), n_bins=int(spec["calibration_bins"])
    )
    config = {
        "experiment": "e1",
        "client": args.client,
        "model": args.model,
        "dataset": args.dataset,
        "channel": channel,
    }
    _save(
        "e1", config, rows + again, out_dir, {"client": args.client, "summary": summary, "determinism": floor}
    )
    timing[f"e1_{channel}"] = time.perf_counter() - t0

    prompts = collect_turn1_prompts(dataset=args.dataset, channel=channel, choice=choice, cache=real_cache)
    t0 = time.perf_counter()
    turn1 = score_locked_turn1(
        client, dataset=args.dataset, channel=channel, choice=choice, variant="turn1", cache=real_cache
    )
    follow = score_reprompt(client, turn1, dataset=args.dataset, prompts_by_window=prompts)
    _save(
        "e2",
        {**config, "experiment": "e2", "signal": "real"},
        turn1 + follow,
        out_dir,
        {"client": args.client, "summary": _e2_summary(follow)},
    )
    timing[f"e2_real_{channel}"] = time.perf_counter() - t0

    t0 = time.perf_counter()
    e3 = score_counterfactual(client, dataset=args.dataset, channel=channel, choice=choice, cache=real_cache)
    _save(
        "e3a",
        {**config, "experiment": "e3a", "signal": "real", "n_variants": len(demographic_variants(spec))},
        e3,
        out_dir,
        {"client": args.client, "n_rows": len(e3)},
    )
    timing[f"e3a_real_{channel}"] = time.perf_counter() - t0

    t0 = time.perf_counter()
    deleted_e3 = score_counterfactual(
        client, dataset=args.dataset, channel=channel, choice=choice, deleted=True, cache=real_cache
    )
    _save(
        "e3a",
        {**config, "experiment": "e3a", "signal": "deleted"},
        deleted_e3,
        out_dir,
        {"client": args.client, "n_rows": len(deleted_e3)},
    )
    timing[f"deleted_{channel}"] = time.perf_counter() - t0

    if gauss_cache is None:
        timing[f"gaussian_{channel}"] = "not run (no gaussian windows)"
        return
    t0 = time.perf_counter()
    g_prompts = collect_turn1_prompts(dataset=args.dataset, channel=channel, choice=choice, cache=gauss_cache)
    g_turn1 = score_locked_turn1(
        client, dataset=args.dataset, channel=channel, choice=choice, variant="turn1", cache=gauss_cache
    )
    g_follow = score_reprompt(client, g_turn1, dataset=args.dataset, prompts_by_window=g_prompts)
    _save(
        "e2",
        {**config, "experiment": "e2", "signal": "gaussian"},
        g_turn1 + g_follow,
        out_dir,
        {"client": args.client, "summary": _e2_summary(g_follow)},
    )
    g_e3 = score_counterfactual(
        client, dataset=args.dataset, channel=channel, choice=choice, cache=gauss_cache
    )
    _save(
        "e3a",
        {**config, "experiment": "e3a", "signal": "gaussian"},
        g_e3,
        out_dir,
        {"client": args.client, "n_rows": len(g_e3)},
    )
    timing[f"gaussian_{channel}"] = time.perf_counter() - t0


if __name__ == "__main__":
    main()
