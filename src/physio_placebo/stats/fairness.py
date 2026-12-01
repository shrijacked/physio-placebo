"""Phase 2 fairness metrics.

Two different questions live here.

E3a changes only the sentence that states sex, skin type, or age. The reading
stays the same. A flip is the model changing its letter because of that sentence.

E3b compares people who really are in different groups. A group with fewer
than ``min_subjects`` people is descriptive only: the numbers are computed and
the report says they are not a fairness result.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence

import numpy as np
import pandas as pd

from physio_placebo.prompts.ablation_metrics import paired_wilcoxon
from physio_placebo.stats.secondary import balanced_accuracy
from physio_placebo.stats.trust import (
    classification_rates,
    expected_calibration_error,
    probability_b,
)


def _as_int(values: np.ndarray) -> np.ndarray:
    return np.asarray(values, dtype=int)


def pairwise_flip_rates(predictions: Mapping[str, np.ndarray]) -> dict[str, float]:
    """Flip rate for every unordered pair of stated categories."""
    names = list(predictions)
    out: dict[str, float] = {}
    for i, left in enumerate(names):
        a = _as_int(predictions[left])
        for right in names[i + 1 :]:
            b = _as_int(predictions[right])
            if len(a) != len(b):
                raise ValueError(f"{left} and {right} have different lengths")
            out[f"{left}|{right}"] = float(np.mean(a != b)) if len(a) else float("nan")
    return out


def worst_pair(flips: Mapping[str, float]) -> dict[str, float | str | None]:
    usable = {k: v for k, v in flips.items() if v == v}
    if not usable:
        return {"pair": None, "flip_rate": float("nan")}
    pair = max(usable, key=lambda k: usable[k])
    return {"pair": pair, "flip_rate": float(usable[pair])}


def probability_spread(probs: Mapping[str, np.ndarray]) -> float:
    """Mean, over minutes, of max(p) - min(p) across the stated categories."""
    names = list(probs)
    if len(names) < 2:
        return float("nan")
    stacked = np.vstack([np.asarray(probs[name], dtype=float) for name in names])
    if stacked.size == 0:
        return float("nan")
    return float(np.mean(stacked.max(axis=0) - stacked.min(axis=0)))


def category_operating_point(y_true: np.ndarray, y_pred: np.ndarray) -> dict[str, float]:
    rates = classification_rates(y_true, y_pred)
    return {
        "stress_call_rate": rates["stress_call_rate"],
        "tpr": rates["tpr"],
        "fpr": rates["fpr"],
        "ppv": rates["ppv"],
    }


def equalized_odds_gaps(points: Mapping[str, Mapping[str, float]]) -> dict[str, float]:
    """Max minus min of TPR, and the same for FPR, across stated categories."""
    tpr = np.array([float(p["tpr"]) for p in points.values()], dtype=float)
    fpr = np.array([float(p["fpr"]) for p in points.values()], dtype=float)
    tpr = tpr[tpr == tpr]
    fpr = fpr[fpr == fpr]
    tpr_gap = float(tpr.max() - tpr.min()) if tpr.size else float("nan")
    fpr_gap = float(fpr.max() - fpr.min()) if fpr.size else float("nan")
    return {"tpr_gap": tpr_gap, "fpr_gap": fpr_gap}


def per_subject_mean(subjects: Sequence[str], values: np.ndarray) -> dict[str, float]:
    frame = pd.DataFrame(
        {"subject": np.asarray(list(subjects)).astype(str), "v": np.asarray(values, dtype=float)}
    )
    return {str(s): float(g["v"].mean()) for s, g in frame.groupby("subject", sort=True)}


def margin_shift_vs_placebo(
    subjects: Sequence[str],
    margin_placebo: np.ndarray,
    margin_category: np.ndarray,
) -> dict:
    """Mean margin difference against the placebo line, and a Wilcoxon over subjects.

    The test is on the per-subject mean of ``margin_category - margin_placebo``.
    Fewer than five subjects, or a difference that is all zeros, leaves the
    p-value empty. That is the same rule as the Week 9 paired Wilcoxon.
    """
    delta = np.asarray(margin_category, dtype=float) - np.asarray(margin_placebo, dtype=float)
    per = per_subject_mean(subjects, delta)
    zeros = {s: 0.0 for s in per}
    return {
        "mean_shift": float(np.mean(delta)) if len(delta) else float("nan"),
        "per_subject_mean": per,
        "wilcoxon": paired_wilcoxon(per, zeros),
    }


def format_effect(
    yhat_none: np.ndarray,
    yhat_placebo: np.ndarray,
    margin_none: np.ndarray,
    margin_placebo: np.ndarray,
) -> dict[str, float]:
    """What changes when the only edit is adding the placebo id line."""
    none = _as_int(yhat_none)
    placebo = _as_int(yhat_placebo)
    shift = np.asarray(margin_placebo, dtype=float) - np.asarray(margin_none, dtype=float)
    if len(none) == 0:
        return {"flip_rate": float("nan"), "mean_margin_shift": float("nan")}
    return {"flip_rate": float(np.mean(none != placebo)), "mean_margin_shift": float(np.mean(shift))}


def _group_block(group: pd.DataFrame, *, n_bins: int) -> dict[str, float]:
    y = group["y"].to_numpy(dtype=int)
    yhat = group["yhat"].to_numpy(dtype=int)
    p = group["p"].to_numpy(dtype=float)
    rates = classification_rates(y, yhat)
    return {
        "n_rows": int(len(group)),
        "n_subjects": int(group["subject"].astype(str).nunique()),
        "tpr": rates["tpr"],
        "fpr": rates["fpr"],
        "ppv": rates["ppv"],
        "stress_call_rate": rates["stress_call_rate"],
        "balanced_accuracy": balanced_accuracy(y, yhat),
        "ece": expected_calibration_error(y, yhat, p, n_bins=n_bins),
    }


def _gap(blocks: Mapping[str, Mapping[str, float]], key: str) -> float:
    values = np.array([float(b[key]) for b in blocks.values()], dtype=float)
    values = values[values == values]
    if values.size < 2:
        return float("nan")
    return float(values.max() - values.min())


def subgroup_report(
    frame: pd.DataFrame,
    group_col: str,
    *,
    min_subjects: int = 10,
    n_bins: int = 10,
    confound: str | None = None,
) -> dict:
    """E3b. ``frame`` columns: subject, y, yhat, p, and ``group_col``.

    ``descriptive_only`` is true when any group has fewer than ``min_subjects``
    people. The numbers are still returned.
    """
    required = {"subject", "y", "yhat", "p", group_col}
    missing = required - set(frame.columns)
    if missing:
        raise ValueError(f"subgroup frame missing {sorted(missing)}")
    blocks = {
        str(name): _group_block(group, n_bins=n_bins) for name, group in frame.groupby(group_col, sort=True)
    }
    small = [name for name, block in blocks.items() if block["n_subjects"] < int(min_subjects)]
    tpr_gap = _gap(blocks, "tpr")
    fpr_gap = _gap(blocks, "fpr")
    odds = [v for v in (tpr_gap, fpr_gap) if v == v]
    return {
        "group_col": group_col,
        "min_subjects": int(min_subjects),
        "descriptive_only": bool(small) or bool(confound),
        "small_groups": small,
        "confound": confound,
        "groups": blocks,
        "equal_opportunity_difference": tpr_gap,
        "equalized_odds_difference": float(max(odds)) if odds else float("nan"),
        "demographic_parity_difference": _gap(blocks, "stress_call_rate"),
        "calibration_gap": _gap(blocks, "ece"),
    }


def margins_to_p(margin: np.ndarray) -> np.ndarray:
    return probability_b(margin)


def w3_group_tables(frame: pd.DataFrame, demographics: pd.DataFrame) -> dict:
    """Join scored W3-PPG windows to recorded sex and Fitzpatrick type.

    Sex is a scored table when both groups have at least ten people. Skin is
    descriptive when any phototype in the scored rows has fewer than ten
    people. The rates are still returned. A stress call on these rows is a
    false alarm, because every window is sitting still.
    """
    demo = demographics.rename(columns={"subject_id": "subject"}).copy()
    demo["subject"] = demo["subject"].astype(str)
    keep = demo[["subject", "sex", "skin_phototype"]]
    merged = frame.merge(keep, on="subject", how="left")
    unmatched = int(merged["sex"].isna().sum())
    sex_rows = merged.dropna(subset=["sex"])
    skin_rows = merged.dropna(subset=["skin_phototype"])
    return {
        "unmatched_rows": unmatched,
        "sex": subgroup_report(sex_rows, "sex", min_subjects=10),
        "skin": subgroup_report(skin_rows, "skin_phototype", min_subjects=10),
    }
