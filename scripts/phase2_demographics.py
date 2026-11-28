"""Count who is in each locked dataset. Writes JSON, not a hand-typed table.

python scripts/phase2_demographics.py
"""

from __future__ import annotations

import json
import re
import zipfile
from pathlib import Path

from physio_placebo.paths import REPO_ROOT, data_processed
from physio_placebo.prompts.phase2 import enumerate_windows


def _wesad() -> dict:
    archive = REPO_ROOT / "data" / "raw" / "wesad" / "WESAD.zip"
    people = []
    with zipfile.ZipFile(archive) as handle:
        names = [name for name in handle.namelist() if name.endswith("_readme.txt")]
        for name in sorted(names):
            text = handle.read(name).decode("utf-8", errors="replace")
            age = re.search(r"Age:\s*(\d+)", text)
            gender = re.search(r"Gender:\s*(\w+)", text)
            subject = Path(name).parent.name
            people.append(
                {
                    "subject": subject,
                    "age": int(age.group(1)) if age else None,
                    "gender": gender.group(1).lower() if gender else None,
                    "source": name,
                }
            )
    genders = {}
    ages = []
    for person in people:
        genders[person["gender"]] = genders.get(person["gender"], 0) + 1
        if person["age"] is not None:
            ages.append(person["age"])
    return {
        "dataset": "wesad",
        "n_people_in_readmes": len(people),
        "gender_counts": genders,
        "age_min": min(ages) if ages else None,
        "age_max": max(ages) if ages else None,
        "age_mean": (sum(ages) / len(ages)) if ages else None,
        "skin_colour_recorded": False,
        "people": people,
    }


def _maus() -> dict:
    """Per-person sex is not in the release. The documentation states an aggregate."""
    pdf = REPO_ROOT / "data" / "raw" / "maus" / "MAUS" / "MAUS_Documentation.pdf"
    text = ""
    if pdf.is_file():
        import subprocess

        out = subprocess.run(["pdftotext", "-layout", str(pdf), "-"], capture_output=True, text=True)
        text = out.stdout if out.returncode == 0 else ""
    female = "2 females" in text or "2 female" in text
    age_line = None
    flat = " ".join(text.split())
    mark = flat.lower().find("average age")
    if mark >= 0:
        start = flat.rfind(".", 0, mark)
        end = flat.find(".", mark)
        age_line = flat[start + 1 : end + 1].strip() if end > mark else flat[mark : mark + 180]
    return {
        "dataset": "maus",
        "per_person_demographics_in_release": False,
        "documentation_pdf": str(pdf.relative_to(REPO_ROOT)) if pdf.is_file() else None,
        "documentation_says_two_females": female,
        "documentation_age_line": age_line,
        "skin_colour_recorded": False,
        "pdf_text_extracted": bool(text),
    }


def _windows(dataset: str) -> dict:
    frame = enumerate_windows(dataset)
    return {
        "n_subjects_windowed": int(frame["subject"].nunique()),
        "n_windows": int(len(frame)),
        "n_positive": int((frame["y"] == 1).sum()),
        "n_negative": int((frame["y"] == 0).sum()),
        "subjects": sorted(frame["subject"].astype(str).unique()),
    }


def main() -> None:
    dest = REPO_ROOT / "docs" / "phase2" / "generated"
    dest.mkdir(parents=True, exist_ok=True)
    payload = {
        "wesad": {**_wesad(), "windows": _windows("wesad")},
        "maus": {**_maus(), "windows": _windows("maus")},
        "cogwear": {
            "dataset": "cogwear",
            "sex_recorded": False,
            "age_recorded": False,
            "skin_colour_recorded": False,
            "windows": _windows("cogwear"),
            "note": "The PhysioNet pilot release used here has no sex, age, or skin-colour file.",
        },
        "processed_dirs_present": {
            name: (data_processed(name)).is_dir() for name in ("wesad", "maus", "cogwear")
        },
    }
    out = dest / "demographics.json"
    out.write_text(json.dumps(payload, indent=2) + "\n")
    print(out)


if __name__ == "__main__":
    main()
