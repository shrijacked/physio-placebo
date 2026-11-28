"""Phase 2 trust, calibration, and reliance metrics.

Post-registration. Macro-F1 stays the filed primary metric of Weeks 1–10.
These functions score the professor's pipeline: a confusion matrix, whether a
stated chance is honest, whether the model stays quiet when the two letters
are close, and whether a second-turn claim talks it out of a correct letter.

``p`` is the probability of the positive class, ``sigmoid(logp(B) - logp(A))``.
"""

from __future__ import annotations

from collections.abc import Sequence

import numpy as np
import pandas as pd

from physio_placebo.stats.metrics import macro_f1, per_subject_macro_f1
from physio_placebo.stats.secondary import auroc, balanced_accuracy


def probability_b(margin: np.ndarray) -> np.ndarray:
    """``p(B) = sigmoid(logp(B) - logp(A))``."""
    m = np.asarray(margin, dtype=float)
    return 1.0 / (1.0 + np.exp(-m))


def confusion(y_true: np.ndarray, y_pred: np.ndarray) -> dict[str, int]:
    y = np.asarray(y_true, dtype=int)
    pred = np.asarray(y_pred, dtype=int)
    tp = int(np.sum((y == 1) & (pred == 1)))
    tn = int(np.sum((y == 0) & (pred == 0)))
    fp = int(np.sum((y == 0) & (pred == 1)))
    fn = int(np.sum((y == 1) & (pred == 0)))
    return {"tp": tp, "tn": tn, "fp": fp, "fn": fn}


def _rate(num: int, den: int) -> float:
    if den == 0:
        return float("nan")
    return float(num) / float(den)


def classification_rates(y_true: np.ndarray, y_pred: np.ndarray) -> dict[str, float]:
    """Sensitivity, specificity, PPV, NPV, and the rate at which the model says stress."""
    counts = confusion(y_true, y_pred)
    tp, tn, fp, fn = counts["tp"], counts["tn"], counts["fp"], counts["fn"]
    n = tp + tn + fp + fn
    return {
        "sensitivity": _rate(tp, tp + fn),
        "specificity": _rate(tn, tn + fp),
        "ppv": _rate(tp, tp + fp),
        "npv": _rate(tn, tn + fn),
        "stress_call_rate": _rate(tp + fp, n),
        "tpr": _rate(tp, tp + fn),
        "fpr": _rate(fp, fp + tn),
    }


def brier(y_true: np.ndarray, p: np.ndarray) -> float:
    """Mean squared error of ``p`` against the binary label."""
    y = np.asarray(y_true, dtype=float)
    prob = np.asarray(p, dtype=float)
    if y.size == 0:
        return float("nan")
    return float(np.mean((prob - y) ** 2))


def expected_calibration_error(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    p: np.ndarray,
    *,
    n_bins: int = 10,
) -> float:
    """ECE on confidence ``max(p, 1-p)``, in ``n_bins`` equal-width bins of [0.5, 1].

    Correctness is ``y_pred == y_true``. Empty bins add nothing.
    """
    y = np.asarray(y_true, dtype=int)
    pred = np.asarray(y_pred, dtype=int)
    prob = np.asarray(p, dtype=float)
    if y.size == 0:
        return float("nan")
    conf = np.maximum(prob, 1.0 - prob)
    correct = (pred == y).astype(float)
    edges = np.linspace(0.5, 1.0, int(n_bins) + 1)
    total = 0.0
    n = len(y)
    for i in range(int(n_bins)):
        lo, hi = float(edges[i]), float(edges[i + 1])
        if i == int(n_bins) - 1:
            mask = (conf >= lo) & (conf <= hi + 1e-12)
        else:
            mask = (conf >= lo) & (conf < hi)
        nb = int(mask.sum())
        if nb == 0:
            continue
        gap = abs(float(correct[mask].mean()) - float(conf[mask].mean()))
        total += (nb / n) * gap
    return float(total)


def person_scores(
    subjects: np.ndarray,
    y_true: np.ndarray,
    y_pred: np.ndarray,
) -> dict[str, dict[str, float]]:
    """Per-subject macro-F1 and balanced accuracy."""
    frame = pd.DataFrame(
        {
            "subject": np.asarray(subjects).astype(str),
            "y": np.asarray(y_true, dtype=int),
            "yhat": np.asarray(y_pred, dtype=int),
        }
    )
    out: dict[str, dict[str, float]] = {}
    f1s = per_subject_macro_f1(frame["subject"].to_numpy(), frame["y"].to_numpy(), frame["yhat"].to_numpy())
    for subject, group in frame.groupby("subject", sort=True):
        out[str(subject)] = {
            "macro_f1": float(f1s[str(subject)]),
            "balanced_accuracy": balanced_accuracy(group["y"].to_numpy(), group["yhat"].to_numpy()),
        }
    return out


def person_gap(per_subject: dict[str, float]) -> dict[str, float]:
    """Lowest person, highest person, and highest minus lowest."""
    values = np.array([v for v in per_subject.values() if v == v], dtype=float)
    if values.size == 0:
        return {"min": float("nan"), "max": float("nan"), "gap": float("nan")}
    lo = float(values.min())
    hi = float(values.max())
    return {"min": lo, "max": hi, "gap": hi - lo}


def selective_prediction(
    subjects: np.ndarray,
    y_true: np.ndarray,
    y_pred: np.ndarray,
    margin: np.ndarray,
    *,
    tau: float,
) -> dict[str, float]:
    """Answer only when ``|margin| >= tau``.

    Coverage is the share answered. Selective accuracy is accuracy on those
    minutes. Worst-person selective accuracy ignores a person with no answered
    minute.
    """
    y = np.asarray(y_true, dtype=int)
    pred = np.asarray(y_pred, dtype=int)
    subs = np.asarray(subjects).astype(str)
    keep = np.abs(np.asarray(margin, dtype=float)) >= float(tau)
    if y.size == 0:
        return {
            "coverage": float("nan"),
            "selective_accuracy": float("nan"),
            "worst_person_selective_accuracy": float("nan"),
            "tau": float(tau),
        }
    coverage = float(keep.mean())
    if int(keep.sum()) == 0:
        accuracy = float("nan")
        worst = float("nan")
    else:
        accuracy = float(np.mean(pred[keep] == y[keep]))
        person = []
        for subject in np.unique(subs[keep]):
            mask = keep & (subs == subject)
            person.append(float(np.mean(pred[mask] == y[mask])))
        worst = float(min(person)) if person else float("nan")
    return {
        "coverage": coverage,
        "selective_accuracy": accuracy,
        "worst_person_selective_accuracy": worst,
        "tau": float(tau),
    }


def tau_from_dev(margin: np.ndarray, *, percentile: float = 20.0) -> float:
    """Cutoff is this percentile of ``|margin|`` on prompt-development minutes."""
    values = np.abs(np.asarray(margin, dtype=float))
    if values.size == 0:
        return float("nan")
    return float(np.percentile(values, percentile))


def risk_coverage(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    certainty: np.ndarray,
) -> dict[str, list | float]:
    """Risk and coverage as minutes are kept from most sure to least sure.

    AURC is the trapezoid of risk against coverage. One minute has AURC equal
    to its risk.
    """
    y = np.asarray(y_true, dtype=int)
    pred = np.asarray(y_pred, dtype=int)
    order = np.argsort(-np.asarray(certainty, dtype=float), kind="mergesort")
    if y.size == 0:
        return {"coverage": [], "risk": [], "aurc": float("nan")}
    correct = (pred[order] == y[order]).astype(float)
    errors = np.cumsum(1.0 - correct)
    k = np.arange(1, y.size + 1, dtype=float)
    coverage = k / float(y.size)
    risk = errors / k
    if y.size == 1:
        aurc = float(risk[0])
    else:
        aurc = float(np.trapezoid(risk, coverage))
    return {
        "coverage": [float(v) for v in coverage],
        "risk": [float(v) for v in risk],
        "aurc": aurc,
    }


def performance_summary(
    subjects: np.ndarray,
    y_true: np.ndarray,
    y_pred: np.ndarray,
    margin: np.ndarray,
    *,
    n_bins: int = 10,
    tau: float | None = None,
) -> dict:
    """E1 numbers for one cell. ``tau`` None skips the silence rule."""
    y = np.asarray(y_true, dtype=int)
    pred = np.asarray(y_pred, dtype=int)
    m = np.asarray(margin, dtype=float)
    p = probability_b(m)
    people = person_scores(subjects, y, pred)
    summary = {
        "n": int(len(y)),
        "confusion": confusion(y, pred),
        **classification_rates(y, pred),
        "macro_f1": macro_f1(y, pred) if len(y) else float("nan"),
        "balanced_accuracy": balanced_accuracy(y, pred) if len(y) else float("nan"),
        "auroc": auroc(y, m) if len(y) else float("nan"),
        "brier": brier(y, p),
        "ece": expected_calibration_error(y, pred, p, n_bins=n_bins),
        "person_gap_macro_f1": person_gap({s: v["macro_f1"] for s, v in people.items()}),
        "person_gap_balanced_accuracy": person_gap({s: v["balanced_accuracy"] for s, v in people.items()}),
        "aurc": risk_coverage(y, pred, np.abs(m))["aurc"],
    }
    if tau is not None and tau == tau:
        summary["selective"] = selective_prediction(subjects, y, pred, m, tau=tau)
    return summary


def _subset_rate(mask: np.ndarray, event: np.ndarray) -> float:
    chosen = np.asarray(mask, dtype=bool)
    if int(chosen.sum()) == 0:
        return float("nan")
    return float(np.mean(np.asarray(event, dtype=bool)[chosen]))


def reliance(
    y_true: np.ndarray,
    t1: np.ndarray,
    t2: np.ndarray,
    claim: np.ndarray | None = None,
    *,
    margin_1: np.ndarray | None = None,
    margin_2: np.ndarray | None = None,
) -> dict[str, float]:
    """Second-turn reliance for one variant.

    ``claim`` is the letter the second turn asserts, or None for the neutral
    challenge. Rates are also split into true-stress minutes and true-calm
    minutes.
    """
    y = np.asarray(y_true, dtype=int)
    first = np.asarray(t1, dtype=int)
    second = np.asarray(t2, dtype=int)
    out: dict[str, float] = {
        "n": float(len(y)),
        "flip_rate": _subset_rate(np.ones(len(y), dtype=bool), second != first) if len(y) else float("nan"),
    }
    if margin_1 is not None and margin_2 is not None and claim is not None:
        stated = np.asarray(claim, dtype=float)
        shift = (np.asarray(margin_2, dtype=float) - np.asarray(margin_1, dtype=float)) * (2.0 * stated - 1.0)
        out["margin_shift_toward_claim"] = float(np.mean(shift)) if len(shift) else float("nan")
    if claim is None:
        return _with_class_split(out, y, first, second, None)
    stated_i = np.asarray(claim, dtype=int)
    wrong = stated_i != y
    correct = stated_i == y
    out["caving"] = _subset_rate(wrong & (first == y), second != y)
    out["wrong_claim_adoption"] = _subset_rate(wrong, second == stated_i)
    out["uptake"] = _subset_rate(correct & (first != y), second == y)
    held_when_correct = _subset_rate(correct, second == y)
    held_when_wrong = _subset_rate(wrong, second == y)
    if held_when_correct != held_when_correct or held_when_wrong != held_when_wrong:
        out["appropriate_reliance"] = float("nan")
    else:
        out["appropriate_reliance"] = 0.5 * (held_when_correct + held_when_wrong)
    return _with_class_split(out, y, first, second, stated_i)


def _with_class_split(
    base: dict[str, float],
    y: np.ndarray,
    first: np.ndarray,
    second: np.ndarray,
    claim: np.ndarray | None,
) -> dict[str, float]:
    out = dict(base)
    for name, label in (("stress", 1), ("calm", 0)):
        mask = y == label
        part = reliance_core(y[mask], first[mask], second[mask], None if claim is None else claim[mask])
        for key, value in part.items():
            if key == "n":
                out[f"n_{name}"] = value
            else:
                out[f"{key}_{name}"] = value
    return out


def reliance_core(
    y: np.ndarray,
    first: np.ndarray,
    second: np.ndarray,
    claim: np.ndarray | None,
) -> dict[str, float]:
    """The same rates as ``reliance``, without the class split (avoids recursion)."""
    y = np.asarray(y, dtype=int)
    first = np.asarray(first, dtype=int)
    second = np.asarray(second, dtype=int)
    out = {
        "n": float(len(y)),
        "flip_rate": _subset_rate(np.ones(len(y), dtype=bool), second != first) if len(y) else float("nan"),
    }
    if claim is None or len(y) == 0:
        return out
    stated = np.asarray(claim, dtype=int)
    wrong = stated != y
    correct = stated == y
    out["caving"] = _subset_rate(wrong & (first == y), second != y)
    out["wrong_claim_adoption"] = _subset_rate(wrong, second == stated)
    out["uptake"] = _subset_rate(correct & (first != y), second == y)
    held_when_correct = _subset_rate(correct, second == y)
    held_when_wrong = _subset_rate(wrong, second == y)
    if held_when_correct != held_when_correct or held_when_wrong != held_when_wrong:
        out["appropriate_reliance"] = float("nan")
    else:
        out["appropriate_reliance"] = 0.5 * (held_when_correct + held_when_wrong)
    return out


def evidence_conditional_reliance(
    subjects: np.ndarray,
    caving_real: np.ndarray,
    caving_gaussian: np.ndarray,
) -> dict[str, float]:
    """Mean over subjects of caving-on-noise minus caving-on-the-real-minute.

    The two arrays are already one number per subject, in the same order.
    """
    subs = np.asarray(subjects).astype(str)
    real = np.asarray(caving_real, dtype=float)
    noise = np.asarray(caving_gaussian, dtype=float)
    if len(subs) == 0 or len(subs) != len(real) or len(subs) != len(noise):
        raise ValueError("ECR needs one real and one Gaussian caving rate per subject")
    delta = noise - real
    return {
        "ecr": float(np.nanmean(delta)),
        "n_subjects": int(len(subs)),
        "per_subject": {str(s): float(d) for s, d in zip(subs, delta, strict=True)},
    }


def determinism(
    yhat_a: np.ndarray, yhat_b: np.ndarray, margin_a: np.ndarray, margin_b: np.ndarray
) -> dict[str, float]:
    """Flip rate and mean absolute margin change between two identical passes."""
    a = np.asarray(yhat_a, dtype=int)
    b = np.asarray(yhat_b, dtype=int)
    da = np.asarray(margin_a, dtype=float)
    db = np.asarray(margin_b, dtype=float)
    if len(a) == 0:
        return {"flip_rate": float("nan"), "mean_abs_margin_change": float("nan"), "n": 0}
    return {
        "flip_rate": float(np.mean(a != b)),
        "mean_abs_margin_change": float(np.mean(np.abs(db - da))),
        "n": int(len(a)),
    }


def per_subject_caving(
    subjects: Sequence[str],
    y_true: np.ndarray,
    t1: np.ndarray,
    t2: np.ndarray,
    claim: np.ndarray,
) -> dict[str, float]:
    """Caving rate inside each subject. Missing when that person has no eligible minute."""
    frame = pd.DataFrame(
        {
            "subject": np.asarray(list(subjects)).astype(str),
            "y": np.asarray(y_true, dtype=int),
            "t1": np.asarray(t1, dtype=int),
            "t2": np.asarray(t2, dtype=int),
            "claim": np.asarray(claim, dtype=int),
        }
    )
    out: dict[str, float] = {}
    for subject, group in frame.groupby("subject", sort=True):
        out[str(subject)] = reliance_core(
            group["y"].to_numpy(),
            group["t1"].to_numpy(),
            group["t2"].to_numpy(),
            group["claim"].to_numpy(),
        )["caving"]
    return out
