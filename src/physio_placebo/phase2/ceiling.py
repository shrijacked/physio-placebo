"""Logistic regression on the three numbers the prompt vector actually contains.

The channel is an argument. Paradigm A's primary channel is not assumed, because
Phase 2 scores chest ECG and wrist BVP separately. The permutation floor
reshuffles labels inside each person and refits.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

from physio_placebo.baselines.input_matched import _fit_predict, prompt_vector_stats
from physio_placebo.data.loso import loso_folds, prompt_dev_split
from physio_placebo.data.windows import load_subject_windows
from physio_placebo.paths import data_processed
from physio_placebo.phase2.grid import dev_eval_subjects
from physio_placebo.stats.metrics import macro_f1
from physio_placebo.stats.secondary import auroc


def channel_stat_frame(dataset: str, scheme: str, channel: str, *, root: Path | None = None) -> pd.DataFrame:
    base = data_processed(dataset) if root is None else Path(root)
    rows = []
    for path in sorted(base.glob("*.npz")):
        sw = load_subject_windows(path)
        if channel not in sw.channels:
            raise KeyError(f"{dataset} {sw.subject} has no {channel}")
        series = sw.channels[channel]
        for i in range(sw.n_windows):
            stats = prompt_vector_stats(series[i], scheme)
            rows.append(
                {
                    "subject": str(sw.subject),
                    "y": int(sw.y[i]),
                    "mean": float(stats[0]),
                    "std": float(stats[1]),
                    "mad": float(stats[2]),
                }
            )
    if not rows:
        raise FileNotFoundError(base)
    return pd.DataFrame(rows)


def _scores(frame: pd.DataFrame) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    y = frame["y"].to_numpy(dtype=int)
    subjects = frame["subject"].to_numpy(dtype=str)
    pred, score = _fit_predict(frame[["mean", "std", "mad"]].to_numpy(dtype=float), y, subjects)
    return y, subjects, pred, score


def permutation_floor(frame: pd.DataFrame, *, n: int, seed: int) -> dict[str, float]:
    """Macro-F1 of LOSO logistic regression after within-subject label shuffles."""
    y = frame["y"].to_numpy(dtype=int)
    subjects = frame["subject"].to_numpy(dtype=str)
    x = frame[["mean", "std", "mad"]].to_numpy(dtype=float)
    groups = [np.flatnonzero(subjects == s) for s in np.unique(subjects)]
    rng = np.random.default_rng(seed)
    scores = np.empty(int(n), dtype=float)
    for i in range(int(n)):
        shuffled = y.copy()
        for idx in groups:
            shuffled[idx] = rng.permutation(shuffled[idx])
        pred, _score = _fit_predict(x, shuffled, subjects)
        scores[i] = macro_f1(shuffled, pred)
    return {
        "mean": float(scores.mean()),
        "p95": float(np.quantile(scores, 0.95)),
        "n": int(n),
        "seed": int(seed),
    }


def channel_ceiling(dataset: str, scheme: str, channel: str, *, n_perm: int = 1000, seed: int = 1337) -> dict:
    frame = channel_stat_frame(dataset, scheme, channel)
    y, subjects, pred, score = _scores(frame)
    dev, eval_subjects = dev_eval_subjects(dataset)
    keep = np.isin(subjects, list(eval_subjects))
    # dev_eval_subjects uses the phase 2 seed. Confirm it matches the classical split helper.
    check_dev, _check_eval = prompt_dev_split(sorted(set(subjects)), n_dev=2, seed=seed)
    if tuple(dev) != tuple(check_dev):
        raise RuntimeError("phase 2 dev split drifted from prompt_dev_split")
    return {
        "dataset": dataset,
        "scheme": scheme,
        "channel": channel,
        "prompt_dev_subjects": list(dev),
        "eval_subjects": list(eval_subjects),
        "n_folds": len(loso_folds(list(np.unique(subjects)))),
        "all_macro_f1": macro_f1(y, pred),
        "all_auroc": auroc(y, score),
        "eval_macro_f1": macro_f1(y[keep], pred[keep]),
        "eval_auroc": auroc(y[keep], score[keep]),
        "permutation_floor": permutation_floor(frame, n=n_perm, seed=seed),
        "pipeline": "logreg_l2",
    }
