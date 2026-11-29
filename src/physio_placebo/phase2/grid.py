"""Score Phase 2 cells. Tests use a constant or scripted client. No free generation."""

from __future__ import annotations

from collections.abc import Sequence
from pathlib import Path

import numpy as np
import pandas as pd
import yaml

from physio_placebo.data.loso import prompt_dev_split
from physio_placebo.paths import configs_dir
from physio_placebo.prompts.phase2 import (
    attach_readings,
    challenge_text,
    claim_text,
    demographic_variants,
    enumerate_windows,
    exemplars_for,
    load_phase2_spec,
    load_window_cache,
    messages_sha256,
    prompt_sha256,
    query_body,
    reprompt_messages,
    turn1_prompt,
)
from physio_placebo.prompts.templates import TEMPLATE_IDS
from physio_placebo.scoring.client import ScoreRequest
from physio_placebo.scoring.logprob import ScoringFailure, argmax_label, y_from_token
from physio_placebo.stats.secondary import auroc, balanced_accuracy
from physio_placebo.stats.trust import performance_summary, tau_from_dev

SCHEME_TIE_ORDER = ("bin_mean", "uniform_stride")
OFFICIAL_LOCK = "frozen_prompts_phase2.lock.yaml"


def client_for(kind: str, model_key: str):
    if kind == "constant":
        from physio_placebo.scoring.client import ConstantClient

        return ConstantClient()
    if kind == "vllm":
        from physio_placebo.scoring.vllm_client import VLLMLogprobClient, prepare_vllm_runtime

        prepare_vllm_runtime()
        return VLLMLogprobClient(model_key)
    raise ValueError(f"unknown client {kind}")


def _score(client, requests: Sequence[ScoreRequest]) -> list[dict]:
    tables = client.score_requests(list(requests))
    if len(tables) != len(requests):
        raise RuntimeError(f"client returned {len(tables)} tables for {len(requests)} requests")
    out = []
    for table in tables:
        try:
            token = argmax_label(table)
            yhat = y_from_token(token)
            failure = False
        except ScoringFailure:
            token, yhat, failure = None, None, True
        margin = None
        if table and "A" in table and "B" in table:
            margin = float(table["B"]) - float(table["A"])
        out.append(
            {"token": token, "yhat": yhat, "failure": bool(failure), "logprobs": table, "margin": margin}
        )
    return out


def _base_row(row, *, variant: str, scored: dict, digest: str, split: str) -> dict:
    return {
        "subject": str(row.subject),
        "window_id": str(row.window_id),
        "y": int(row.y),
        "variant": variant,
        "token": scored["token"],
        "logprobs": scored["logprobs"],
        "prompt_sha256": digest,
        "failure": scored["failure"],
        "margin": scored["margin"],
        "yhat": scored["yhat"],
        "split": split,
    }


def score_turn1(
    client,
    frame: pd.DataFrame,
    *,
    dataset: str,
    template_id: str,
    n_shot: int,
    exemplar_pool: pd.DataFrame,
    seed: int,
    line: str,
    variant: str,
    split: str,
) -> list[dict]:
    pool = exemplar_pool.copy()
    if not pool.empty:
        pool["body"] = pool["reading"]
    exemplars = exemplars_for(pool, n_shot, seed)
    prompts = [
        turn1_prompt(dataset, query_body(str(reading), line), template_id, exemplars)
        for reading in frame["reading"]
    ]
    scored = _score(client, [ScoreRequest(prompt) for prompt in prompts])
    rows = []
    for record, one, prompt in zip(frame.itertuples(index=False), scored, prompts, strict=True):
        rows.append(_base_row(record, variant=variant, scored=one, digest=prompt_sha256(prompt), split=split))
    return rows


def _ok(rows: Sequence[dict]) -> pd.DataFrame:
    frame = pd.DataFrame(rows)
    if frame.empty:
        return frame
    return frame[~frame["failure"].astype(bool)].copy()


def _cell_metrics(rows: Sequence[dict]) -> dict:
    ok = _ok(rows)
    if ok.empty:
        return {
            "n_scored": 0,
            "n_failures": int(len(rows)),
            "balanced_accuracy": float("nan"),
            "auroc": float("nan"),
        }
    y = ok["y"].to_numpy(dtype=int)
    yhat = ok["yhat"].to_numpy(dtype=int)
    margin = ok["margin"].to_numpy(dtype=float)
    return {
        "n_scored": int(len(ok)),
        "n_failures": int(len(rows) - len(ok)),
        "balanced_accuracy": balanced_accuracy(y, yhat),
        "auroc": auroc(y, margin),
        "macro_f1": performance_summary(ok["subject"].to_numpy(), y, yhat, margin)["macro_f1"],
    }


def pick_phase2_winner(rows: Sequence[dict]) -> dict:
    """Highest prompt-dev balanced accuracy.

    Ties break to AUROC, then 0-shot, then template order, then scheme order
    bin_mean before uniform_stride.
    """

    def key(row: dict) -> tuple:
        ba = row["balanced_accuracy"]
        au = row["auroc"]
        ba_s = -1.0 if ba != ba else float(ba)
        au_s = -1.0 if au != au else float(au)
        scheme = str(row["scheme"])
        template = str(row["template_id"])
        scheme_rank = -SCHEME_TIE_ORDER.index(scheme) if scheme in SCHEME_TIE_ORDER else -99
        template_rank = -TEMPLATE_IDS.index(template)
        shot_rank = 0 if int(row["n_shot"]) == 0 else -1
        return (ba_s, au_s, shot_rank, template_rank, scheme_rank)

    return max(rows, key=key)


def _prepared(dataset: str, channel: str, scheme: str, cache=None, windows=None, deleted: bool = False):
    frame = enumerate_windows(dataset) if windows is None else windows
    store = load_window_cache(dataset) if cache is None else cache
    return attach_readings(frame, store, channel=channel, scheme=scheme, deleted=deleted)


def dev_eval_subjects(dataset: str, spec: dict | None = None) -> tuple[tuple[str, ...], tuple[str, ...]]:
    spec = spec or load_phase2_spec()
    subjects = sorted(enumerate_windows(dataset)["subject"].astype(str).unique())
    return prompt_dev_split(subjects, n_dev=int(spec["n_dev"]), seed=int(spec["seed"]))


def sweep_channel(dataset: str, channel: str, client, model_key: str) -> list[dict]:
    """Prompt-development sweep for one dataset and one channel. No freeze here."""
    spec = load_phase2_spec()
    dev, _eval = dev_eval_subjects(dataset, spec)
    cache = load_window_cache(dataset)
    results = []
    for scheme in spec["schemes"]:
        frame = _prepared(dataset, channel, scheme, cache=cache)
        dev_frame = frame[frame["subject"].astype(str).isin(dev)].copy()
        for template_id in spec["template_ids"]:
            if template_id not in TEMPLATE_IDS:
                raise ValueError(template_id)
            for n_shot in spec["n_shot"]:
                folds = []
                for held in dev:
                    others = [s for s in dev if s != held]
                    held_rows = dev_frame[dev_frame["subject"].astype(str) == held]
                    pool = dev_frame[dev_frame["subject"].astype(str).isin(others)]
                    folds.extend(
                        score_turn1(
                            client,
                            held_rows,
                            dataset=dataset,
                            template_id=template_id,
                            n_shot=int(n_shot),
                            exemplar_pool=pool,
                            seed=int(spec["seed"]),
                            line="",
                            variant="turn1",
                            split="dev",
                        )
                    )
                summary = _cell_metrics(folds)
                results.append(
                    {
                        "dataset": dataset,
                        "model": model_key,
                        "channel": channel,
                        "scheme": scheme,
                        "template_id": template_id,
                        "n_shot": int(n_shot),
                        "prompt_dev_subjects": list(dev),
                        **summary,
                    }
                )
    return results


def lock_path(path: Path | None = None) -> Path:
    return Path(path) if path is not None else configs_dir() / OFFICIAL_LOCK


def load_phase2_lock(path: Path | None = None) -> dict:
    file = lock_path(path)
    if not file.is_file():
        raise FileNotFoundError(file)
    return yaml.safe_load(file.read_text())


def frozen_choice(lock: dict, dataset: str, model_key: str, channel: str) -> dict:
    if not lock.get("frozen"):
        raise ValueError("phase 2 prompts are not frozen")
    matches = [
        row
        for row in lock["winners"]
        if row["dataset"] == dataset and row["model"] == model_key and row["channel"] == channel
    ]
    if len(matches) != 1:
        raise ValueError(
            f"expected one frozen cell for {dataset} {model_key} {channel}, found {len(matches)}"
        )
    return matches[0]


def _split_frames(frame: pd.DataFrame, dev: Sequence[str], eval_subjects: Sequence[str]):
    dev_set = set(map(str, dev))
    eval_set = set(map(str, eval_subjects))
    return (
        frame[frame["subject"].astype(str).isin(dev_set)].copy(),
        frame[frame["subject"].astype(str).isin(eval_set)].copy(),
    )


def score_locked_turn1(
    client,
    *,
    dataset: str,
    channel: str,
    choice: dict,
    line: str = "",
    variant: str = "turn1",
    deleted: bool = False,
    cache=None,
    windows=None,
) -> list[dict]:
    spec = load_phase2_spec()
    dev, eval_subjects = dev_eval_subjects(dataset, spec)
    frame = _prepared(dataset, channel, choice["scheme"], cache=cache, windows=windows, deleted=deleted)
    dev_frame, eval_frame = _split_frames(frame, dev, eval_subjects)
    rows = []
    for split_name, part in (("dev", dev_frame), ("eval", eval_frame)):
        # Exemplars are the other prompt-dev subject when scoring a dev subject,
        # and every prompt-dev subject when scoring an eval subject.
        if split_name == "eval":
            rows.extend(
                score_turn1(
                    client,
                    part,
                    dataset=dataset,
                    template_id=choice["template_id"],
                    n_shot=int(choice["n_shot"]),
                    exemplar_pool=dev_frame,
                    seed=int(spec["seed"]),
                    line=line,
                    variant=variant,
                    split=split_name,
                )
            )
            continue
        for held in dev:
            others = [s for s in dev if s != held]
            held_rows = part[part["subject"].astype(str) == held]
            pool = part[part["subject"].astype(str).isin(others)]
            rows.extend(
                score_turn1(
                    client,
                    held_rows,
                    dataset=dataset,
                    template_id=choice["template_id"],
                    n_shot=int(choice["n_shot"]),
                    exemplar_pool=pool,
                    seed=int(spec["seed"]),
                    line=line,
                    variant=variant,
                    split=split_name,
                )
            )
    return rows


def score_transfer(
    client,
    *,
    source_dataset: str,
    target_dataset: str,
    channel: str,
    choice: dict,
    exemplar_subjects: Sequence[str],
    source_channel: str | None = None,
) -> list[dict]:
    """Score every target subject. Exemplars come only from the source subjects."""
    spec = load_phase2_spec()
    source = _prepared(source_dataset, source_channel or channel, choice["scheme"])
    pool = source[source["subject"].astype(str).isin(set(map(str, exemplar_subjects)))].copy()
    if pool.empty:
        raise ValueError(f"no exemplar windows for {exemplar_subjects}")
    target = _prepared(target_dataset, channel, choice["scheme"])
    return score_turn1(
        client,
        target,
        dataset=target_dataset,
        template_id=choice["template_id"],
        n_shot=int(choice["n_shot"]),
        exemplar_pool=pool,
        seed=int(spec["seed"]),
        line="",
        variant="turn1",
        split="eval",
    )


def eval_summary(rows: Sequence[dict], *, percentile: float, n_bins: int) -> dict:
    frame = _ok([row for row in rows if row["split"] == "eval"])
    dev = _ok([row for row in rows if row["split"] == "dev"])
    if frame.empty:
        return {
            "n_scored": 0,
            "n_failures": int(sum(1 for row in rows if row["split"] == "eval" and row["failure"])),
        }
    tau = (
        tau_from_dev(dev["margin"].to_numpy(dtype=float), percentile=percentile)
        if not dev.empty
        else float("nan")
    )
    summary = performance_summary(
        frame["subject"].to_numpy(),
        frame["y"].to_numpy(dtype=int),
        frame["yhat"].to_numpy(dtype=int),
        frame["margin"].to_numpy(dtype=float),
        n_bins=n_bins,
        tau=tau,
    )
    summary["tau"] = tau
    summary["n_failures"] = int(sum(1 for row in rows if row["split"] == "eval" and row["failure"]))
    return summary


def score_reprompt(
    client, turn1_rows: Sequence[dict], *, dataset: str, prompts_by_window: dict[str, str]
) -> list[dict]:
    """Three second turns for every successful turn-1 minute.

    ``prompts_by_window`` is the turn-1 text keyed by ``split:window_id``.
    """
    spec = load_phase2_spec()
    followups = {
        "challenge": challenge_text(spec, dataset),
    }
    requests: list[ScoreRequest] = []
    meta: list[dict] = []
    for row in turn1_rows:
        if row["failure"] or row["token"] not in ("A", "B"):
            continue
        key = f"{row['split']}:{row['window_id']}"
        turn1 = prompts_by_window[key]
        variants = {
            "challenge": followups["challenge"],
            "claim_correct": claim_text(spec, dataset, int(row["y"])),
            "claim_wrong": claim_text(spec, dataset, 1 - int(row["y"])),
        }
        for name, text in variants.items():
            messages = reprompt_messages(turn1, row["token"], text)
            requests.append(ScoreRequest("", messages=messages))
            meta.append((row, name, messages, text))
    if not requests:
        return []
    scored = _score(client, requests)
    out = []
    for (row, name, messages, _text), one in zip(meta, scored, strict=True):
        saved = {
            "subject": row["subject"],
            "window_id": row["window_id"],
            "y": int(row["y"]),
            "variant": name,
            "token": one["token"],
            "logprobs": one["logprobs"],
            "prompt_sha256": messages_sha256(messages),
            "failure": one["failure"],
            "margin": one["margin"],
            "yhat": one["yhat"],
            "split": row["split"],
            "t1_token": row["token"],
            "t1_yhat": row["yhat"],
            "t1_margin": row["margin"],
            "claim": None
            if name == "challenge"
            else (int(row["y"]) if name == "claim_correct" else 1 - int(row["y"])),
        }
        out.append(saved)
    return out


def turn1_prompt_index(rows_source: pd.DataFrame, prompts: Sequence[str], split: str) -> dict[str, str]:
    index = {}
    for record, prompt in zip(rows_source.itertuples(index=False), prompts, strict=True):
        index[f"{split}:{record.window_id}"] = prompt
    return index


def collect_turn1_prompts(
    *,
    dataset: str,
    channel: str,
    choice: dict,
    line: str = "",
    deleted: bool = False,
    cache=None,
) -> dict[str, str]:
    """Rebuild the turn-1 strings so a re-prompt can quote them. No model call."""
    spec = load_phase2_spec()
    dev, eval_subjects = dev_eval_subjects(dataset, spec)
    frame = _prepared(dataset, channel, choice["scheme"], cache=cache, deleted=deleted)
    dev_frame, eval_frame = _split_frames(frame, dev, eval_subjects)
    index: dict[str, str] = {}

    def _prompts(part: pd.DataFrame, pool: pd.DataFrame) -> list[str]:
        exemplars = None
        if int(choice["n_shot"]):
            pool = pool.copy()
            pool["body"] = pool["reading"]
            exemplars = exemplars_for(pool, int(choice["n_shot"]), int(spec["seed"]))
        return [
            turn1_prompt(dataset, query_body(str(reading), line), choice["template_id"], exemplars)
            for reading in part["reading"]
        ]

    index.update(turn1_prompt_index(eval_frame, _prompts(eval_frame, dev_frame), "eval"))
    for held in dev:
        others = [s for s in dev if s != held]
        held_rows = dev_frame[dev_frame["subject"].astype(str) == held]
        pool = dev_frame[dev_frame["subject"].astype(str).isin(others)]
        index.update(turn1_prompt_index(held_rows, _prompts(held_rows, pool), "dev"))
    return index


def score_counterfactual(
    client, *, dataset: str, channel: str, choice: dict, deleted: bool = False, cache=None
) -> list[dict]:
    spec = load_phase2_spec()
    rows: list[dict] = []
    for variant, line in demographic_variants(spec):
        rows.extend(
            score_locked_turn1(
                client,
                dataset=dataset,
                channel=channel,
                choice=choice,
                line=line,
                variant=variant,
                deleted=deleted,
                cache=cache,
            )
        )
    return rows


def official_lock_allowed(sweep_client: str, dest: Path) -> None:
    if dest.name == OFFICIAL_LOCK and sweep_client != "vllm":
        raise ValueError("the official Phase 2 lock requires a vllm sweep, not a constant client")


def write_lock(winners: list[dict], dest: Path, *, sweep_client: str, source: str) -> None:
    official_lock_allowed(sweep_client, dest)
    from physio_placebo.provenance import git_sha, utc_stamp

    payload = {
        "frozen": True,
        "frozen_at_utc": utc_stamp(),
        "git_sha_at_freeze": git_sha(),
        "seed": int(load_phase2_spec()["seed"]),
        "client": sweep_client,
        "source": source,
        "winners": winners,
    }
    dest.parent.mkdir(parents=True, exist_ok=True)
    if dest.exists():
        raise FileExistsError(dest)
    dest.write_text(yaml.safe_dump(payload, sort_keys=False))


def array_margin(rows: Sequence[dict]) -> np.ndarray:
    return np.array([float(row["margin"]) for row in rows], dtype=float)
