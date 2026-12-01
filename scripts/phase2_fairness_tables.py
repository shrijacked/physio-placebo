"""Sex and age tables from saved rows. Small groups stay descriptive_only.

    python scripts/phase2_fairness_tables.py
"""

from __future__ import annotations

import gzip
import json
from pathlib import Path

import pandas as pd

from physio_placebo.paths import REPO_ROOT
from physio_placebo.stats.fairness import subgroup_report, w3_group_tables
from physio_placebo.stats.trust import probability_b


def _rows(path: Path) -> pd.DataFrame:
    records = []
    with gzip.open(path, "rt", encoding="utf-8") as handle:
        for line in handle:
            row = json.loads(line)
            if row.get("failure") or row.get("variant") not in (None, "turn1"):
                continue
            if row.get("yhat") is None or row.get("margin") is None:
                continue
            records.append(row)
    frame = pd.DataFrame(records)
    if frame.empty:
        return frame
    frame["p"] = probability_b(frame["margin"].to_numpy(dtype=float))
    return frame


def _latest(pattern: str) -> Path | None:
    found = sorted((REPO_ROOT / "results" / "phase2").glob(pattern))
    return found[-1] if found else None


def wesad_sex(frame: pd.DataFrame) -> dict:
    demo = json.loads((REPO_ROOT / "docs/phase2/generated/demographics.json").read_text())
    people = pd.DataFrame(demo["wesad"]["people"])
    people["subject"] = people["subject"].astype(str)
    merged = frame.merge(people[["subject", "gender"]], on="subject", how="left")
    merged = merged.rename(columns={"gender": "sex"})
    return subgroup_report(
        merged,
        "sex",
        min_subjects=10,
        confound="WESAD readmes have 3 women. The table is descriptive_only.",
    )


def wearable_tables(frame: pd.DataFrame) -> dict:
    info = pd.read_csv(REPO_ROOT / "data/raw/phase2/wearable/subject-info.csv")
    info.columns = [c.strip() for c in info.columns]
    info = info.rename(columns={info.columns[0]: "subject", "Gender": "sex", "Age": "age"})
    info["subject"] = info["subject"].astype(str).str.strip()
    info["sex"] = info["sex"].astype(str).str.strip()
    merged = frame.merge(info[["subject", "sex", "age"]], on="subject", how="left")
    ages = pd.to_numeric(merged["age"], errors="coerce")
    merged["age_bin"] = "missing"
    merged.loc[ages <= 21, "age_bin"] = "le21"
    merged.loc[(ages >= 22) & (ages <= 24), "age_bin"] = "22to24"
    merged.loc[ages >= 25, "age_bin"] = "ge25"
    confound = (
        "Subject ids starting with S are protocol version 1 and are the men. "
        "Ids starting with f are version 2. A sex gap is confounded with protocol version."
    )
    return {
        "sex": subgroup_report(merged.dropna(subset=["sex"]), "sex", min_subjects=10, confound=confound),
        "age": subgroup_report(merged, "age_bin", min_subjects=10),
    }


def _w3() -> dict:
    info_path = REPO_ROOT / "data/raw/phase2/w3_ppg/subject_data.csv"
    note = (
        "Windows are 30 s of sitting still. The longest still bout is 56 s, so a 60 s "
        "window does not fit. There is no stress task. A stress call is a false alarm. "
        "Sex is scored when both groups have at least 10 people. Skin stays descriptive "
        "when any phototype in the scored rows has fewer than 10 people, and the rate is still printed."
    )
    models: dict[str, dict] = {}
    if info_path.is_file():
        info = pd.read_csv(info_path)
        clinical = []
        for rows in sorted((REPO_ROOT / "results" / "phase2").glob("w3_ppg_*/**/rows.jsonl.gz")):
            run_path = rows.parent / "run.json"
            if not run_path.is_file():
                continue
            config = json.loads(run_path.read_text())["config"]
            model = str(config.get("model"))
            tables = w3_group_tables(_rows(rows), info)
            tables["rows"] = str(rows.relative_to(REPO_ROOT))
            tables["template_id"] = config.get("template_id")
            tables["n_shot"] = config.get("n_shot")
            tables["scheme"] = config.get("scheme")
            models[model] = tables
            if config.get("template_id") == "clinical":
                clinical.append(model)
        if clinical:
            note += (
                " The frozen template for "
                + ", ".join(sorted(clinical))
                + " says 60-second. These windows are 30 seconds."
            )
    else:
        note += " subject_data.csv is not on this machine, so no table was joined."
    return {"note": note, "models": models}


def main() -> None:
    out = {"wesad_sex": {}, "wearable": None, "maus": None, "cogwear": None}
    for path in sorted((REPO_ROOT / "results" / "phase2").glob("wesad_llama31/e1/*/run.json")):
        config = json.loads(path.read_text())["config"]
        channel = config.get("channel")
        rows = path.parent / "rows.jsonl.gz"
        if channel and rows.is_file():
            table = wesad_sex(_rows(rows))
            table["channel"] = channel
            table["readme_counts"] = {"male": 12, "female": 3}
            table["note"] = (
                "Joined to S*_readme.txt. S8 is one of the three women and is a prompt-dev subject. "
                "The table uses every scored minute, including prompt-dev."
            )
            out["wesad_sex"][channel] = table
            out.setdefault("wesad_rows", {})[channel] = str(rows.relative_to(REPO_ROOT))
    out["maus"] = {
        "per_person_sex": False,
        "note": "MAUS documentation says 2 females. No per-person sex file is in the release.",
    }
    out["cogwear"] = {
        "per_person_sex": False,
        "skin_color": False,
        "note": "CogWear release used here has no sex and no skin-color file.",
    }
    out["step"] = {
        "downloaded": False,
        "note": (
            "BigIdeasLab_STEP (PhysioNet bigideaslab-step-hr-smartwatch 1.0) "
            "returned HTTP 403 on 2026-11-30 for the file listing and for SHA256SUMS.txt. "
            "The page says only registered users who sign the data use agreement can access the files. "
            "No Fitzpatrick table was computed from STEP. The recorded-skin table is W3-PPG."
        ),
    }
    out["w3_ppg"] = _w3()
    wearable = _latest("wearable_stress/*/rows.jsonl.gz")
    if wearable is None:
        wearable = _latest("transfer/*/rows.jsonl.gz")
    info = REPO_ROOT / "data/raw/phase2/wearable/subject-info.csv"
    if wearable and wearable.is_file() and info.is_file():
        out["wearable"] = wearable_tables(_rows(wearable))
        out["wearable_rows"] = str(wearable.relative_to(REPO_ROOT))
    dest = REPO_ROOT / "docs" / "phase2" / "generated" / "fairness_tables.json"
    dest.write_text(json.dumps(out, indent=2, default=str) + "\n")
    print(dest)


if __name__ == "__main__":
    main()
