"""Write one Phase 2 run directory. Never overwrites an existing directory."""

from __future__ import annotations

import gzip
import json
from pathlib import Path

from physio_placebo.paths import REPO_ROOT
from physio_placebo.provenance import config_hash, run_metadata, utc_stamp


def make_run_dir(experiment: str, config: dict, *, root: Path | None = None) -> Path:
    base = Path(root) if root is not None else REPO_ROOT / "results" / "phase2" / experiment
    dest = base / f"{utc_stamp()}_{config_hash(config)[:8]}"
    dest.mkdir(parents=True, exist_ok=False)
    return dest


def write_run(dest: Path, config: dict, rows: list[dict], *, extra: dict | None = None) -> None:
    meta = run_metadata(config)
    meta["sync_manifest"] = {"host": "local", "note": "no server sync on this run"}
    if extra:
        meta.update(extra)
    (dest / "run.json").write_text(json.dumps(meta, indent=2, default=str) + "\n")
    with gzip.open(dest / "rows.jsonl.gz", "wt", encoding="utf-8") as handle:
        for row in rows:
            handle.write(json.dumps(row, default=str) + "\n")


def read_rows(path: Path) -> list[dict]:
    opener = gzip.open if str(path).endswith(".gz") else open
    with opener(path, "rt", encoding="utf-8") as handle:
        return [json.loads(line) for line in handle if line.strip()]
