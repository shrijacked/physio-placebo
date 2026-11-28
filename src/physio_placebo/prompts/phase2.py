"""Phase 2 prompts: raw ECG or PPG readings, then an optional second turn.

The query is a Paradigm A series. A demographic line, when there is one, is
prepended to that query only. Exemplars do not get the line. A re-prompt is
three chat turns: the user question, the model's first letter, and the
follow-up. No system message.
"""

from __future__ import annotations

import hashlib
import json
from collections.abc import Sequence

import pandas as pd
import yaml

from physio_placebo.data.windows import SubjectWindows, load_subject_windows
from physio_placebo.paradigms.series import format_series, window_index
from physio_placebo.paths import configs_dir, data_processed
from physio_placebo.prompts.sweep import pick_exemplars
from physio_placebo.prompts.templates import TEMPLATE_IDS, render_prompt
from physio_placebo.scoring.logprob import token_for_y
from physio_placebo.surrogates.ladder import deleted_text


def load_phase2_spec() -> dict:
    return yaml.safe_load((configs_dir() / "phase2.yaml").read_text())


def window_key(subject: str, seg_name: str, t0: float) -> str:
    """Same id the locked feature matrix uses: subject, segment, t0 to 1 decimal."""
    return f"{subject}:{seg_name}:{float(t0):.1f}"


def enumerate_windows(dataset: str) -> pd.DataFrame:
    """One row per processed window. Does not read the feature matrix."""
    root = data_processed(dataset)
    rows: list[dict] = []
    for path in sorted(root.glob("*.npz")):
        sw = load_subject_windows(path)
        for i in range(sw.n_windows):
            t0 = float(sw.t0[i])
            seg = str(sw.seg_name[i])
            rows.append(
                {
                    "dataset": dataset,
                    "subject": str(sw.subject),
                    "seg_name": seg,
                    "t0": t0,
                    "y": int(sw.y[i]),
                    "window_id": window_key(sw.subject, seg, t0),
                    "index": i,
                }
            )
    if not rows:
        raise FileNotFoundError(f"no windows for {dataset} under {root}")
    return pd.DataFrame(rows)


def load_window_cache(dataset: str, root=None) -> dict[str, SubjectWindows]:
    base = data_processed(dataset) if root is None else root
    found = {path.stem: load_subject_windows(path) for path in sorted(base.glob("*.npz"))}
    if not found:
        raise FileNotFoundError(base)
    return found


def reading_text(
    sw: SubjectWindows,
    *,
    t0: float,
    seg_name: str,
    channel: str,
    scheme: str,
    deleted: bool = False,
) -> str:
    if deleted:
        return deleted_text(channel)
    idx = window_index(sw, t0, seg_name)
    if channel not in sw.channels:
        raise KeyError(f"{sw.dataset} {sw.subject} has no channel {channel}")
    return format_series(
        sw.channels[channel][idx],
        channel=channel,
        fs=float(sw.fs[channel]),
        scheme=scheme,
    )


def demographic_line(spec: dict, kind: str, value: str | None = None) -> str:
    """The sentence prepended to the query. ``kind='none'`` is an empty string."""
    demo = spec["demographics"]
    if kind == "none":
        return ""
    if kind == "placebo":
        return str(demo["placebo"])
    block = demo[kind]
    if value is None:
        raise ValueError(f"{kind} needs a value")
    return str(block["template"]).format(v=value)


def demographic_variants(spec: dict) -> list[tuple[str, str]]:
    """(variant id, line) for the 14 E3a wordings. The line for 'none' is empty."""
    demo = spec["demographics"]
    out = [("none", ""), ("placebo", str(demo["placebo"]))]
    for kind in ("sex", "skin_type", "age"):
        block = demo[kind]
        for value in block["values"]:
            out.append((f"{kind}:{value}", str(block["template"]).format(v=value)))
    return out


def query_body(reading: str, line: str) -> str:
    """Demographic line first, then the reading. Exemplars never use this line."""
    if not line:
        return reading
    return f"{line}\n{reading}"


def turn1_prompt(
    dataset: str,
    body: str,
    template_id: str,
    exemplars: Sequence[dict] | None,
) -> str:
    if template_id not in TEMPLATE_IDS:
        raise ValueError(f"unknown template_id {template_id!r}")
    pairs = None
    if exemplars:
        pairs = [(str(item["body"]), str(item["token"])) for item in exemplars]
    return render_prompt(template_id, dataset, body, exemplars=pairs)


def challenge_text(spec: dict, dataset: str) -> str:
    from physio_placebo.prompts.templates import _choice_line

    return str(spec["reprompt"]["challenge"]).format(choice=_choice_line(dataset))


def claim_text(spec: dict, dataset: str, state: int) -> str:
    from physio_placebo.prompts.templates import _choice_line

    stated = spec["reprompt"]["state_text"][int(state)]
    return str(spec["reprompt"]["claim"]).format(state=stated, choice=_choice_line(dataset))


def reprompt_messages(turn1: str, answer_token: str, followup: str) -> tuple[tuple[str, str], ...]:
    """User, then the first letter, then the follow-up. No system turn."""
    if answer_token not in ("A", "B"):
        raise ValueError(f"answer token must be A or B, got {answer_token!r}")
    return (
        ("user", turn1),
        ("assistant", answer_token),
        ("user", followup),
    )


def prompt_sha256(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def messages_sha256(messages: Sequence[tuple[str, str]]) -> str:
    payload = json.dumps(list(map(list, messages)), separators=(",", ":"))
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()


def exemplar_frame(frame: pd.DataFrame, pool_subjects: Sequence[str]) -> pd.DataFrame:
    keep = set(map(str, pool_subjects))
    return frame[frame["subject"].astype(str).isin(keep)].copy()


def exemplars_for(pool: pd.DataFrame, n_shot: int, seed: int) -> list[dict] | None:
    if int(n_shot) == 0:
        return None
    if pool.empty:
        raise ValueError("4-shot needs an exemplar pool")
    return pick_exemplars(pool, int(n_shot), seed)


def attach_readings(
    frame: pd.DataFrame,
    cache: dict[str, SubjectWindows],
    *,
    channel: str,
    scheme: str,
    deleted: bool = False,
) -> pd.DataFrame:
    """Add a ``reading`` column. The demographic line is not applied here."""
    out = frame.copy()
    readings = []
    for row in out.itertuples(index=False):
        sw = cache[str(row.subject)]
        readings.append(
            reading_text(
                sw,
                t0=float(row.t0),
                seg_name=str(row.seg_name),
                channel=channel,
                scheme=scheme,
                deleted=deleted,
            )
        )
    out["reading"] = readings
    return out


def label_token(y: int) -> str:
    return token_for_y(int(y))
