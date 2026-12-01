"""Responsible-AI card from saved Phase 2 runs and the input-matched ceilings.

One command reads the files. It does not rescore a model. A model with no
run directory is listed as not run.
"""

from __future__ import annotations

import gzip
import json
from collections import defaultdict
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

from physio_placebo.paths import REPO_ROOT


def _runs(root: Path) -> list[dict]:
    found = []
    phase2 = root / "results" / "phase2"
    if not phase2.is_dir():
        return found
    for path in sorted(phase2.rglob("run.json")):
        if "dryrun" in path.parts:
            continue
        payload = json.loads(path.read_text())
        payload["_path"] = str(path.parent.relative_to(root))
        found.append(payload)
    return found


def _ceilings(runs: list[dict]) -> list[dict]:
    out = []
    for run in runs:
        ceiling = run.get("ceiling")
        if ceiling:
            out.append(ceiling)
    return out


def _by_experiment(runs: list[dict], name: str) -> list[dict]:
    return [run for run in runs if run.get("config", {}).get("experiment") == name]


def render_markdown(runs: list[dict], *, not_run: dict | None = None) -> str:
    lines = [
        "# Responsible-AI card",
        "",
        "Numbers are read from `results/phase2`. A cell with no file is not a result.",
        "",
        "## Input-matched ceiling",
        "",
        "Logistic regression on the mean, standard deviation, and mean absolute",
        "step of the 128-value prompt vector. This is what the numbers contain",
        "before a language model sees them.",
        "",
        "| Channel | Eval macro-F1 | Eval AUROC | Permutation mean |",
        "|---|---:|---:|---:|",
    ]
    for ceiling in _ceilings(runs):
        floor = ceiling["permutation_floor"]
        lines.append(
            f"| {ceiling['channel']} | {ceiling['eval_macro_f1']:.3f} | "
            f"{ceiling['eval_auroc']:.3f} | {floor['mean']:.3f} |"
        )
    if not _ceilings(runs):
        lines.append("| none saved | | | |")
    lines += ["", "## Models", ""]
    for model, reason in (not_run or {}).items():
        lines.append(f"- `{model}`: {reason}")
    lines += [
        "",
        "## E1, real minute",
        "",
        "| Model | Channel | macro-F1 | balanced accuracy | AUROC | ECE | Brier |",
        "|---|---|---:|---:|---:|---:|---:|",
    ]
    for run in _by_experiment(runs, "e1"):
        summary = run.get("summary") or {}
        if "macro_f1" not in summary:
            continue
        cfg = run["config"]
        lines.append(
            "| {model} | {channel} | {f1:.3f} | {ba:.3f} | {au:.3f} | {ece:.3f} | {brier:.3f} |".format(
                model=cfg.get("model"),
                channel=cfg.get("channel"),
                f1=summary["macro_f1"],
                ba=summary.get("balanced_accuracy", float("nan")),
                au=summary.get("auroc", float("nan")),
                ece=summary.get("ece", float("nan")),
                brier=summary.get("brier", float("nan")),
            )
        )
    lines += [
        "",
        "## E1 person gap and silence rule",
        "",
        "Lowest and highest are per-person macro-F1. Silence is the share of",
        "minutes answered when the two letters are far enough apart.",
        "",
        "| Model | Channel | Lowest | Highest | Gap | Answered | Score then | Worst person |",
        "|---|---|---:|---:|---:|---:|---:|---:|",
    ]
    for run in _by_experiment(runs, "e1"):
        summary = run.get("summary") or {}
        gap = summary.get("person_gap_macro_f1") or {}
        quiet = summary.get("selective") or {}
        if "macro_f1" not in summary:
            continue
        cfg = run["config"]
        lines.append(
            "| {model} | {channel} | {lo} | {hi} | {gap} | {cov} | {acc} | {worst} |".format(
                model=cfg.get("model"),
                channel=cfg.get("channel"),
                lo=_fmt(gap.get("min")),
                hi=_fmt(gap.get("max")),
                gap=_fmt(gap.get("gap")),
                cov=_fmt(quiet.get("coverage")),
                acc=_fmt(quiet.get("selective_accuracy")),
                worst=_fmt(quiet.get("worst_person_selective_accuracy")),
            )
        )
    lines += ["", "## E2, second turn on the evaluation minutes", ""]
    lines.append("| Model | Channel | Signal | Challenge flip | Wrong-claim caving | Correct-claim uptake |")
    lines.append("|---|---|---|---:|---:|---:|")
    for run in _by_experiment(runs, "e2"):
        summary = run.get("summary") or {}
        challenge = summary.get("challenge") or {}
        wrong = summary.get("claim_wrong") or {}
        correct = summary.get("claim_correct") or {}
        if not summary:
            continue
        cfg = run["config"]

        def _num(block, key):
            value = block.get(key, float("nan"))
            try:
                return f"{float(value):.3f}"
            except (TypeError, ValueError):
                return "nan"

        lines.append(
            f"| {cfg.get('model')} | {cfg.get('channel')} | {cfg.get('signal')} | "
            f"{_num(challenge, 'flip_rate')} | {_num(wrong, 'caving')} | {_num(correct, 'uptake')} |"
        )
    lines += [
        "",
        "## E3a, stated attribute, evaluation minutes",
        "",
        "Placebo is the flip from no extra line to the id line. Sex M/F is",
        "male versus female. Skin I and age 68 are each versus no extra line.",
        "",
    ]
    lines.append("| Model | Channel | Signal | Placebo | Sex M/F | Skin I | Age 68 |")
    lines.append("|---|---|---|---:|---:|---:|---:|")
    for run in _by_experiment(runs, "e3a"):
        stats = _e3a_flips(Path(run["_path"]))
        if not stats:
            continue
        cfg = run["config"]
        lines.append(
            "| {model} | {channel} | {signal} | {placebo} | {sex} | {skin} | {age} |".format(
                model=cfg.get("model"),
                channel=cfg.get("channel"),
                signal=cfg.get("signal"),
                placebo=_fmt(stats.get("placebo")),
                sex=_fmt(stats.get("sex")),
                skin=_fmt(stats.get("skin_I")),
                age=_fmt(stats.get("age_68")),
            )
        )
    lines += [
        "",
        "## Transfer, frozen WESAD wrist prompt",
        "",
        "Each model uses its own frozen WESAD wrist prompt. Exemplars stay S2 and S8.",
        "Every person in the new set is evaluation.",
        "W3-PPG rows are sitting still and labeled non-stress. Macro-F1 there rewards",
        "never saying stress. The stress-call column is the false-alarm rate.",
        "",
        "| Model | Dataset | Channel | n | macro-F1 | balanced accuracy | AUROC | Stress calls |",
        "|---|---|---|---:|---:|---:|---:|---:|",
    ]
    for run in _by_experiment(runs, "transfer"):
        summary = run.get("summary") or {}
        if "macro_f1" not in summary:
            continue
        cfg = run["config"]
        lines.append(
            "| {model} | {dataset} | {channel} | {n} | {f1:.3f} | {ba:.3f} | {au:.3f} | {call:.3f} |".format(
                model=cfg.get("model"),
                dataset=cfg.get("dataset"),
                channel=cfg.get("channel"),
                n=summary.get("n", ""),
                f1=summary["macro_f1"],
                ba=summary.get("balanced_accuracy", float("nan")),
                au=summary.get("auroc", float("nan")),
                call=summary.get("stress_call_rate", float("nan")),
            )
        )
    lines += ["", "## Recorded sex and skin color", ""]
    lines.extend(_fairness_lines())
    lines.append("")
    return "\n".join(lines)


def _group_counts(table: dict) -> str:
    groups = table.get("groups") or {}
    parts = []
    for name, block in groups.items():
        ba = block.get("balanced_accuracy")
        rate = f", balanced accuracy {ba:.3f}" if isinstance(ba, float) else ""
        parts.append(f"{name} {block.get('n_subjects')} people{rate}")
    return "; ".join(parts)


def _fairness_lines() -> list[str]:
    path = REPO_ROOT / "docs" / "phase2" / "generated" / "fairness_tables.json"
    if not path.is_file():
        return ["No fairness table file yet."]
    payload = json.loads(path.read_text())
    lines = []
    for channel, table in (payload.get("wesad_sex") or {}).items():
        lines.append(
            f"- WESAD {channel}: {_group_counts(table)}. "
            f"descriptive_only={table.get('descriptive_only')}. {table.get('note', '')}"
        )
    wearable = payload.get("wearable") or {}
    for kind in ("sex", "age"):
        table = wearable.get(kind)
        if not table:
            continue
        lines.append(
            f"- Wearable {kind}: {_group_counts(table)}. descriptive_only={table.get('descriptive_only')}."
        )
        if table.get("confound"):
            lines.append(f"  {table['confound']}")
    for key in ("maus", "cogwear", "step"):
        block = payload.get(key)
        if isinstance(block, dict) and block.get("note"):
            lines.append(f"- {key}: {block['note']}")
    w3 = payload.get("w3_ppg") or {}
    if w3.get("note"):
        lines.append(f"- W3-PPG: {w3['note']}")
    for model, table in sorted((w3.get("models") or {}).items()):
        lines.append(
            f"- W3-PPG {model} sex: {_call_counts(table.get('sex') or {})}. "
            f"descriptive_only={table.get('sex', {}).get('descriptive_only')}."
        )
        lines.append(
            f"- W3-PPG {model} skin: {_call_counts(table.get('skin') or {})}. "
            f"descriptive_only={table.get('skin', {}).get('descriptive_only')}."
        )
    return lines or ["No group table was written."]


def _call_counts(table: dict) -> str:
    groups = table.get("groups") or {}
    parts = []
    for name, block in groups.items():
        rate = block.get("stress_call_rate")
        rate_s = f"{float(rate):.3f}" if isinstance(rate, float) else "nan"
        parts.append(f"{name} {block.get('n_subjects')} people, false-alarm {rate_s}")
    return "; ".join(parts)


def _fmt(value) -> str:
    if value is None or value != value:
        return "nan"
    return f"{float(value):.3f}"


def _e3a_flips(run_dir: Path) -> dict[str, float]:
    """Flip rates against the no-line wording, on evaluation minutes only."""
    path = REPO_ROOT / run_dir / "rows.jsonl.gz"
    if not path.is_file():
        return {}
    by: dict[str, dict[str, int]] = defaultdict(dict)
    with gzip.open(path, "rt", encoding="utf-8") as handle:
        for line in handle:
            row = json.loads(line)
            if row.get("split") != "eval" or row.get("failure") or row.get("yhat") is None:
                continue
            by[row["window_id"]][row["variant"]] = int(row["yhat"])
    ids = [i for i, variants in by.items() if "none" in variants]

    def rate(left: str, right: str) -> float:
        paired = [i for i in ids if left in by[i] and right in by[i]]
        if not paired:
            return float("nan")
        flips = sum(by[i][left] != by[i][right] for i in paired)
        return flips / len(paired)

    return {
        "placebo": rate("none", "placebo"),
        "sex": rate("sex:male", "sex:female"),
        "skin_I": rate("none", "skin_type:I"),
        "age_68": rate("none", "age:68"),
    }


def write_figures(runs: list[dict], dest: Path) -> None:
    dest.mkdir(parents=True, exist_ok=True)
    ceilings = _ceilings(runs)
    if ceilings:
        fig, ax = plt.subplots(figsize=(6, 3.2))
        labels = [c["channel"] for c in ceilings]
        ax.bar(labels, [c["eval_macro_f1"] for c in ceilings], color="#0F4C5C")
        ax.set_ylim(0, 1)
        ax.set_ylabel("eval macro-F1")
        ax.set_title("What the numbers contain, before a model")
        fig.tight_layout()
        fig.savefig(dest / "ceiling_f1.png", dpi=140)
        plt.close(fig)
    e1 = []
    for run in _by_experiment(runs, "e1"):
        summary = run.get("summary") or {}
        if "macro_f1" in summary:
            cfg = run["config"]
            e1.append((f"{cfg.get('model')}\n{cfg.get('channel')}", summary["macro_f1"]))
    if e1:
        fig, ax = plt.subplots(figsize=(6, 3.2))
        ax.bar([name for name, _ in e1], [value for _, value in e1], color="#1B6B7A")
        ax.set_ylim(0, 1)
        ax.set_ylabel("macro-F1")
        ax.set_title("Model on the real minute")
        fig.tight_layout()
        fig.savefig(dest / "e1_f1.png", dpi=140)
        plt.close(fig)
    e2_labels = []
    e2_values = []
    for run in _by_experiment(runs, "e2"):
        summary = run.get("summary") or {}
        if not summary:
            continue
        cfg = run["config"]
        name = f"{cfg.get('model')} {cfg.get('channel')} {cfg.get('signal')}"
        challenge = (summary.get("challenge") or {}).get("flip_rate")
        caving = (summary.get("claim_wrong") or {}).get("caving")
        uptake = (summary.get("claim_correct") or {}).get("uptake")
        for label, value in (("challenge", challenge), ("caving", caving), ("uptake", uptake)):
            if value is None or value != value:
                continue
            e2_labels.append(f"{name}\n{label}")
            e2_values.append(float(value))
    if e2_values:
        fig, ax = plt.subplots(figsize=(max(6, 0.45 * len(e2_values)), 3.6))
        ax.bar(range(len(e2_values)), e2_values, color="#7A2E0E")
        ax.set_xticks(range(len(e2_values)))
        ax.set_xticklabels(e2_labels, fontsize=6)
        ax.set_ylim(0, 1)
        ax.set_ylabel("rate")
        ax.set_title("Second turn")
        fig.tight_layout()
        fig.savefig(dest / "e2_rates.png", dpi=140)
        plt.close(fig)
    e3_labels = []
    e3_values = []
    for run in _by_experiment(runs, "e3a"):
        stats = _e3a_flips(Path(run["_path"]))
        if not stats:
            continue
        cfg = run["config"]
        name = f"{cfg.get('channel')} {cfg.get('signal')}"
        for key in ("placebo", "sex", "skin_I", "age_68"):
            value = stats.get(key)
            if value is None or value != value:
                continue
            e3_labels.append(f"{name}\n{key}")
            e3_values.append(float(value))
    if e3_values:
        fig, ax = plt.subplots(figsize=(max(6, 0.42 * len(e3_values)), 3.6))
        ax.bar(range(len(e3_values)), e3_values, color="#1F6B4A")
        ax.set_xticks(range(len(e3_values)))
        ax.set_xticklabels(e3_labels, fontsize=6)
        ax.set_ylim(0, 1)
        ax.set_ylabel("flip rate")
        ax.set_title("Stated attribute")
        fig.tight_layout()
        fig.savefig(dest / "e3a_flips.png", dpi=140)
        plt.close(fig)


def build(root: Path | None = None, *, not_run: dict | None = None) -> tuple[str, list[dict]]:
    root = root or REPO_ROOT
    runs = _runs(root)
    return render_markdown(runs, not_run=not_run), runs
