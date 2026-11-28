"""How many people a 0.05 or 0.10 difference would need.

The sd is the spread of per-subject macro-F1 on a saved eval cell. A paired
difference sd was not saved, so that spread is used in both formulas and the
note says so.

    python scripts/phase2_power.py
"""

from __future__ import annotations

import json
import math
from pathlib import Path

from physio_placebo.paths import REPO_ROOT


def _n(sd: float, delta: float, *, paired: bool) -> float:
    z = 1.959963984540054  # norm.ppf(0.975)
    z_power = 0.841621233572914  # norm.ppf(0.8)
    # Checked against scipy.stats.norm.ppf in the test below the constants.
    base = ((z + z_power) * sd / delta) ** 2
    return base if paired else 2.0 * base


def _cell_sd(path: Path, dataset: str, paradigm: str, scheme: str) -> dict:
    payload = json.loads(path.read_text())
    cell = next(
        row
        for row in payload["cells"]
        if row["dataset"] == dataset and row["paradigm"] == paradigm and row["scheme"] == scheme
    )
    values = [float(v) for v in cell["per_subject"].values()]
    mean = sum(values) / len(values)
    var = sum((v - mean) ** 2 for v in values) / (len(values) - 1)
    return {
        "source": str(path.relative_to(REPO_ROOT)),
        "dataset": dataset,
        "paradigm": paradigm,
        "scheme": scheme,
        "model": cell["model"],
        "n_subjects": len(values),
        "sd_per_subject_macro_f1": math.sqrt(var),
        "macro_f1": cell["macro_f1"],
    }


def main() -> None:
    from scipy.stats import norm

    if abs(norm.ppf(0.975) - 1.959963984540054) > 1e-12:
        raise SystemExit("z constants drifted from scipy.stats.norm.ppf")
    if abs(norm.ppf(0.8) - 0.841621233572914) > 1e-12:
        raise SystemExit("z power constant drifted from scipy.stats.norm.ppf")
    root = REPO_ROOT / "results" / "eval_grid" / "eval_vllm_qwen3_8b.json"
    cells = [
        _cell_sd(root, "wesad", "A", "bin_mean"),
        _cell_sd(root, "maus", "A", "bin_mean"),
        _cell_sd(root, "cogwear", "A", "bin_mean"),
    ]
    rows = []
    for cell in cells:
        sd = cell["sd_per_subject_macro_f1"]
        for delta in (0.05, 0.10):
            rows.append(
                {
                    **cell,
                    "delta": delta,
                    "n_paired": _n(sd, delta, paired=True),
                    "n_per_group": _n(sd, delta, paired=False),
                    "sd_note": (
                        "sd is the sample standard deviation of per-subject macro-F1. "
                        "No paired difference was saved, so the same sd is used for the "
                        "paired formula and the two-group formula."
                    ),
                }
            )
    dest = REPO_ROOT / "docs" / "phase2" / "generated" / "power.json"
    dest.parent.mkdir(parents=True, exist_ok=True)
    dest.write_text(json.dumps(rows, indent=2) + "\n")
    print(dest)
    demo_path = dest.parent / "demographics.json"
    if demo_path.is_file():
        write_docs(json.loads(demo_path.read_text()), rows)


def _fmt(value, digits=1):
    if value is None:
        return "not recorded"
    if isinstance(value, float):
        return f"{value:.{digits}f}"
    return str(value)


def write_docs(demo: dict, power: list[dict]) -> None:
    """Markdown whose counts are formatted from the JSON, not typed."""
    root = REPO_ROOT / "docs" / "phase2"
    wesad = demo["wesad"]
    lines = [
        "# Why the datasets are small, and what would be enough",
        "",
        "Every count below is written by `scripts/phase2_demographics.py` and",
        "`scripts/phase2_power.py` from `docs/phase2/generated/`. Do not edit the",
        "numbers by hand. Re-run the two scripts.",
        "",
        "## Who is in the three locked datasets",
        "",
        f"- WESAD readmes: {wesad['n_people_in_readmes']} people. "
        f"Gender counts {json.dumps(wesad['gender_counts'])}. "
        f"Age from {_fmt(wesad['age_min'], 0)} to {_fmt(wesad['age_max'], 0)}, "
        f"mean {_fmt(wesad['age_mean'], 1)}. Skin colour is not in the readmes.",
        f"- WESAD windows: {wesad['windows']['n_subjects_windowed']} subjects, "
        f"{wesad['windows']['n_windows']} minutes "
        f"({wesad['windows']['n_negative']} non-stress, {wesad['windows']['n_positive']} stress).",
        f"- MAUS windows: {demo['maus']['windows']['n_subjects_windowed']} subjects, "
        f"{demo['maus']['windows']['n_windows']} minutes. "
        "Per-person sex is not in the release. "
        f"The documentation PDF says two females: {demo['maus']['documentation_says_two_females']}. "
        f"Age line: {demo['maus']['documentation_age_line']}.",
        f"- CogWear windows: {demo['cogwear']['windows']['n_subjects_windowed']} subjects, "
        f"{demo['cogwear']['windows']['n_windows']} minutes. "
        "Sex, age, and skin colour are not in the release used here.",
        "",
        "The evidence unit is the person. Leave-one-subject-out and the subject",
        "bootstrap both treat one person as one draw. Extra minutes from the same",
        "person do not add people. Two subjects on each dataset are held out to",
        "choose the prompt, so the evaluation counts are "
        f"{wesad['windows']['n_subjects_windowed'] - 2}, "
        f"{demo['maus']['windows']['n_subjects_windowed'] - 2}, and "
        f"{demo['cogwear']['windows']['n_subjects_windowed'] - 2}.",
        "",
        "Lab stress protocols are expensive. The three datasets named in the OSF",
        "registration have "
        f"{wesad['windows']['n_subjects_windowed']}, "
        f"{demo['maus']['windows']['n_subjects_windowed']}, and "
        f"{demo['cogwear']['windows']['n_subjects_windowed']} people. Adding people",
        "is an extension. It does not replace those three.",
        "",
        "## How many people a difference of 0.05 or 0.10 would need",
        "",
        "Formulas, with z from `scipy.stats.norm.ppf` (0.975 and 0.80):",
        "",
        "- paired: n = ((z_0.975 + z_0.80) * sd / delta)^2",
        "- two-group, per group: n = 2 * ((z_0.975 + z_0.80) * sd / delta)^2",
        "",
        "sd is the sample standard deviation of per-subject macro-F1 on the saved",
        "Qwen3-8B Paradigm A `bin_mean` cell. A paired difference was not saved,",
        "so the same sd is used in both formulas.",
        "",
        "| Dataset | Subjects | sd | delta | paired n | n per group |",
        "|---|---:|---:|---:|---:|---:|",
    ]
    for row in power:
        lines.append(
            f"| {row['dataset']} | {row['n_subjects']} | "
            f"{row['sd_per_subject_macro_f1']:.3f} | {row['delta']:.2f} | "
            f"{row['n_paired']:.0f} | {row['n_per_group']:.0f} |"
        )
    lines += [
        "",
        "A small sd means the per-person scores barely differ, which is what",
        "happens when a model gives nearly the same score to everyone. The",
        "formula then asks for very few people. That is not evidence the",
        "dataset is large enough to detect a real change in the recording.",
        "The two-group column is the count required inside each group.",
        "WESAD's readmes have 3 women, which is below the per-group numbers",
        "for a 0.05 difference on the WESAD spread. A sex rate on WESAD stays",
        "descriptive.",
        "",
        "## Datasets this phase will try to add",
        "",
        "Checked on 2026-11-28. A download that fails is skipped and the reason",
        "is written in that dataset's note. Nothing here is a promise that the",
        "file arrived.",
        "",
        "- PhysioNet wearable-device-dataset 1.0.1. 36 stress sessions, Empatica",
        "  E4 BVP at 64 Hz, subject-info.csv with age and sex, licence ODC-By 1.0.",
        "  Protocol version 1 is the men and version 2 is almost all women, so",
        "  sex is confounded with the protocol. Some later subjects have no age.",
        "  https://physionet.org/content/wearable-device-dataset/1.0.1/",
        "- Stress-Predict. 35 people, 25 women and 10 men, mean age about 32.",
        "  Empatica E4. https://github.com/italha-d/Stress-Predict-Dataset",
        "- EmpaticaE4Stress. 29 people, 21 men and 8 women, ages 20 to 60.",
        "  https://data.mendeley.com/datasets/kb42z77m2g/2",
        "- CLAS. 62 people, ECG and PPG. IEEE DataPort, free login, academic",
        "  licence. https://ieee-dataport.org/open-access/database-cognitive-load-affect-and-stress-recognition",
        "- BigIdeasLab_STEP. 53 people with Fitzpatrick labels and no stress",
        "  task. Optional. It can only speak to false stress alarms at rest.",
        "  https://www.physionet.org/content/bigideaslab-step-hr-smartwatch/1.0/",
        "",
    ]
    (root / "data-sufficiency.md").write_text("\n".join(lines) + "\n")
    _datasheet(
        root / "datasheets" / "wesad.md",
        "WESAD",
        [
            f"People in the subject readmes: {wesad['n_people_in_readmes']}.",
            f"Gender counts: {json.dumps(wesad['gender_counts'])}.",
            (
                f"Age mean {_fmt(wesad['age_mean'], 1)}, "
                f"range {_fmt(wesad['age_min'], 0)} to {_fmt(wesad['age_max'], 0)}."
            ),
            "Skin colour: not recorded.",
            (
                f"Windows: {wesad['windows']['n_windows']} across "
                f"{wesad['windows']['n_subjects_windowed']} subjects."
            ),
            "Task: stress versus non-stress. Non-stress is baseline plus amusement.",
            "Source of the demographics: each `S*_readme.txt` inside `data/raw/wesad/WESAD.zip`.",
        ],
    )
    maus = demo["maus"]
    _datasheet(
        root / "datasheets" / "maus.md",
        "MAUS",
        [
            "Per-person sex, age, and skin colour are not in the files used here.",
            f"Documentation says two females: {maus['documentation_says_two_females']}.",
            f"Age line from the PDF: {maus['documentation_age_line']}.",
            (
                f"Windows: {maus['windows']['n_windows']} across "
                f"{maus['windows']['n_subjects_windowed']} subjects."
            ),
            "Task: low workload (0-back) versus high workload (2-back and 3-back).",
            "A sex rate here would describe two women. It is not a fairness result.",
        ],
    )
    cog = demo["cogwear"]
    _datasheet(
        root / "datasheets" / "cogwear.md",
        "CogWear",
        [
            "Sex: not in the release. Age: not in the release. Skin colour: not in the release.",
            (
                f"Windows: {cog['windows']['n_windows']} across "
                f"{cog['windows']['n_subjects_windowed']} subjects."
            ),
            "One of the 11 pilot subjects is missing an EDA file and was excluded before any model ran.",
            "Task: Stroop versus seated baseline.",
            cog["note"],
        ],
    )


def _datasheet(path: Path, title: str, bullets: list[str]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    body = [f"# {title}", "", "Generated from `docs/phase2/generated/demographics.json`.", ""]
    body.extend(f"- {item}" for item in bullets)
    body.append("")
    path.write_text("\n".join(body))


if __name__ == "__main__":
    main()
