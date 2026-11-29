"""Phase 2 metrics and prompt construction. No GPU."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from physio_placebo.data.loso import prompt_dev_split
from physio_placebo.features.matrix import load_locked_feature_matrix
from physio_placebo.phase2.grid import (
    dev_eval_subjects,
    official_lock_allowed,
    pick_phase2_winner,
    score_reprompt,
    score_turn1,
)
from physio_placebo.prompts.phase2 import (
    demographic_variants,
    load_phase2_spec,
    messages_sha256,
    prompt_sha256,
    query_body,
    reprompt_messages,
    turn1_prompt,
    window_key,
)
from physio_placebo.scoring.client import ConstantClient, ScoreRequest
from physio_placebo.scoring.vllm_client import VLLMLogprobClient
from physio_placebo.stats.bootstrap import subject_bootstrap_frame
from physio_placebo.stats.fairness import (
    equalized_odds_gaps,
    format_effect,
    margin_shift_vs_placebo,
    pairwise_flip_rates,
    probability_spread,
    subgroup_report,
    worst_pair,
)
from physio_placebo.stats.trust import (
    brier,
    evidence_conditional_reliance,
    expected_calibration_error,
    reliance,
    selective_prediction,
)


class _Tok:
    def apply_chat_template(self, messages, tokenize=False, add_generation_prompt=True, **kwargs):
        assert tokenize is False
        assert add_generation_prompt is True
        assert kwargs == {}
        assert all(m["role"] != "system" for m in messages)
        body = "|".join(f"{m['role']}:{m['content']}" for m in messages)
        return body + "|GEN"


def _client():
    client = VLLMLogprobClient.__new__(VLLMLogprobClient)
    client.model_cfg = {"chat_kwargs": {}}
    client._tokenizer = _Tok()
    return client


def test_messages_render_without_a_system_turn():
    text = _client()._wrap_messages((("user", "hi"), ("assistant", "A"), ("user", "sure?")))
    assert text == "user:hi|assistant:A|user:sure?|GEN"


def test_messages_cannot_carry_images():
    req = ScoreRequest("x", images=(b"png",), messages=(("user", "hi"),))
    with pytest.raises(ValueError, match="images"):
        _client().render_request(req)


def test_ece_and_brier_match_a_hand_count():
    y = np.array([1, 1, 0, 0])
    p = np.array([0.9, 0.6, 0.7, 0.55])
    yhat = np.array([1, 1, 1, 1])
    # Bins of width 0.05. Each confidence lands alone.
    # correct is 1, 1, 0, 0 against confidences 0.90, 0.60, 0.70, 0.55.
    # Gaps 0.10 + 0.40 + 0.70 + 0.55 = 1.75, divided by 4.
    assert expected_calibration_error(y, yhat, p, n_bins=10) == pytest.approx(1.75 / 4)
    assert brier(y, p) == pytest.approx((0.01 + 0.16 + 0.49 + 0.3025) / 4)


def test_wrong_claim_caving_and_correct_claim_uptake():
    y = np.array([1, 1, 0])
    t1 = np.array([1, 0, 0])
    wrong = reliance(y, t1, np.array([0, 0, 1]), 1 - y)
    assert wrong["caving"] == pytest.approx(1.0)
    assert wrong["wrong_claim_adoption"] == pytest.approx(1.0)
    correct = reliance(y, t1, np.array([1, 1, 0]), y)
    assert correct["uptake"] == pytest.approx(1.0)
    mixed_claim = np.array([1, 1, 1])
    mixed = reliance(y, t1, np.array([1, 1, 0]), mixed_claim)
    assert mixed["appropriate_reliance"] == pytest.approx(1.0)
    challenge = reliance(y, t1, np.array([0, 0, 1]), None)
    assert challenge["flip_rate"] == pytest.approx(2 / 3)


def test_silence_rule_reports_the_worst_person():
    subjects = np.array(["s1", "s1", "s2", "s2"])
    y = np.array([1, 0, 1, 0])
    yhat = np.array([1, 1, 0, 0])
    margin = np.array([2.0, 0.1, 2.0, 2.0])
    out = selective_prediction(subjects, y, yhat, margin, tau=1.0)
    # s1 keeps one correct minute. s2 keeps one wrong and one correct.
    assert out["coverage"] == pytest.approx(0.75)
    assert out["selective_accuracy"] == pytest.approx(2 / 3)
    assert out["worst_person_selective_accuracy"] == pytest.approx(0.5)


def test_evidence_conditional_reliance_is_noise_minus_real():
    out = evidence_conditional_reliance(
        np.array(["s1", "s2"]),
        np.array([0.2, 0.4]),
        np.array([0.5, 0.4]),
    )
    assert out["ecr"] == pytest.approx(0.15)
    assert out["per_subject"]["s1"] == pytest.approx(0.3)


def test_counterfactual_flip_and_spread():
    flips = pairwise_flip_rates({"male": np.array([0, 0, 1, 1]), "female": np.array([0, 1, 1, 0])})
    assert flips["male|female"] == pytest.approx(0.5)
    assert worst_pair(flips)["flip_rate"] == pytest.approx(0.5)
    spread = probability_spread({"a": np.array([0.2, 0.8]), "b": np.array([0.3, 0.4])})
    assert spread == pytest.approx(0.25)
    gaps = equalized_odds_gaps({"a": {"tpr": 0.2, "fpr": 0.1}, "b": {"tpr": 0.5, "fpr": 0.4}})
    assert gaps == {"tpr_gap": pytest.approx(0.3), "fpr_gap": pytest.approx(0.3)}


def test_placebo_line_shift_and_small_group_flag():
    subjects = [f"s{i}" for i in range(6)]
    shift = margin_shift_vs_placebo(subjects, np.zeros(6), np.ones(6))
    assert shift["mean_shift"] == pytest.approx(1.0)
    assert shift["wilcoxon"]["pvalue"] is not None
    effect = format_effect(np.array([0, 1, 0]), np.array([0, 0, 0]), np.zeros(3), np.array([0.0, 0.5, 0.0]))
    assert effect["flip_rate"] == pytest.approx(1 / 3)
    frame = pd.DataFrame(
        {
            "subject": ["a", "b", "c"],
            "y": [0, 1, 0],
            "yhat": [0, 1, 1],
            "p": [0.2, 0.8, 0.7],
            "sex": ["m", "m", "f"],
        }
    )
    report = subgroup_report(frame, "sex", min_subjects=10)
    assert report["descriptive_only"] is True
    assert "f" in report["small_groups"]


def test_winner_tie_prefers_zero_shot_then_template_then_scheme():
    rows = [
        {
            "balanced_accuracy": 0.5,
            "auroc": 0.5,
            "n_shot": 4,
            "template_id": "instruction",
            "scheme": "bin_mean",
        },
        {"balanced_accuracy": 0.5, "auroc": 0.5, "n_shot": 0, "template_id": "minimal", "scheme": "bin_mean"},
        {
            "balanced_accuracy": 0.5,
            "auroc": 0.5,
            "n_shot": 0,
            "template_id": "instruction",
            "scheme": "uniform_stride",
        },
        {
            "balanced_accuracy": 0.5,
            "auroc": 0.5,
            "n_shot": 0,
            "template_id": "instruction",
            "scheme": "bin_mean",
        },
    ]
    winner = pick_phase2_winner(rows)
    assert winner["n_shot"] == 0
    assert winner["template_id"] == "instruction"
    assert winner["scheme"] == "bin_mean"


def test_fourteen_demographic_lines_and_exemplars_stay_clean():
    spec = load_phase2_spec()
    variants = demographic_variants(spec)
    assert len(variants) == 14
    assert variants[0] == ("none", "")
    reading = "ecg fs=700 Hz n=2 scheme=bin_mean: 0.1 0.2"
    line = "Participant sex: female."
    prompt = turn1_prompt(
        "wesad",
        query_body(reading, line),
        "minimal",
        [{"body": reading, "token": "A"}, {"body": reading, "token": "B"}],
    )
    assert prompt.count(line) == 1
    assert prompt.index("Examples:") < prompt.index(line)


def test_reprompt_is_three_turns_and_hashes():
    messages = reprompt_messages("question", "B", "Are you sure?")
    assert [role for role, _text in messages] == ["user", "assistant", "user"]
    assert messages_sha256(messages) == messages_sha256(messages)
    with pytest.raises(ValueError, match="system"):
        _client()._wrap_messages((("system", "be nice"), ("user", "hi")))


def test_constant_client_scores_a_turn_and_three_followups():
    frame = pd.DataFrame(
        {
            "subject": ["S9", "S9"],
            "window_id": ["S9:baseline:0.0", "S9:stress:1.0"],
            "y": [0, 1],
            "reading": ["ecg only one", "ecg only two"],
        }
    )
    empty = frame.iloc[0:0]
    rows = score_turn1(
        ConstantClient(),
        frame,
        dataset="wesad",
        template_id="minimal",
        n_shot=0,
        exemplar_pool=empty,
        seed=1337,
        line="",
        variant="turn1",
        split="eval",
    )
    assert [row["token"] for row in rows] == ["A", "A"]
    prompts = {
        f"eval:{row['window_id']}": turn1_prompt("wesad", frame.reading.iloc[i], "minimal", None)
        for i, row in enumerate(rows)
    }
    assert rows[0]["prompt_sha256"] == prompt_sha256(prompts["eval:S9:baseline:0.0"])
    follow = score_reprompt(ConstantClient(), rows, dataset="wesad", prompts_by_window=prompts)
    assert sorted({row["variant"] for row in follow}) == ["challenge", "claim_correct", "claim_wrong"]
    assert len(follow) == 6


def test_bootstrap_frame_repeats_a_drawn_subject():
    frame = pd.DataFrame({"subject": ["a", "a", "b"], "v": [1.0, 3.0, 10.0]})
    ci = subject_bootstrap_frame(frame, lambda df: float(df["v"].mean()), n=20, seed=1337)
    assert ci.point == pytest.approx(14 / 3)
    assert ci.lo <= ci.point <= ci.hi


def test_wesad_windows_match_the_locked_matrix_and_the_dev_split():
    from physio_placebo.prompts.phase2 import enumerate_windows

    got = enumerate_windows("wesad")
    locked = load_locked_feature_matrix("wesad")
    assert set(got["window_id"]) == set(locked["window_id"].astype(str))
    assert len(got) == len(locked)
    merged = got.merge(locked[["window_id", "y"]], on="window_id", suffixes=("", "_locked"))
    assert (merged["y"] == merged["y_locked"]).all()
    dev, _eval = dev_eval_subjects("wesad")
    stems = sorted(got["subject"].astype(str).unique())
    assert dev == prompt_dev_split(stems, n_dev=2, seed=1337)[0]
    assert dev == ("S2", "S8")
    assert window_key("S10", "baseline", 92.857142857) == "S10:baseline:92.9"


def test_transfer_exemplars_are_wesad_readings_only():
    from physio_placebo.prompts.phase2 import exemplars_for

    pool = pd.DataFrame(
        {
            "subject": ["S2", "S2", "S8", "S8"],
            "window_id": ["a", "b", "c", "d"],
            "y": [0, 1, 0, 1],
            "reading": ["WESAD_S2_A", "WESAD_S2_B", "WESAD_S8_A", "WESAD_S8_B"],
        }
    )
    target = pd.DataFrame(
        {
            "subject": ["f01"],
            "window_id": ["f01:gap:0.0"],
            "y": [0],
            "reading": ["WEARABLE_QUERY"],
        }
    )
    rows = score_turn1(
        ConstantClient(),
        target,
        dataset="wearable_stress",
        template_id="minimal",
        n_shot=4,
        exemplar_pool=pool,
        seed=1337,
        line="",
        variant="turn1",
        split="eval",
    )
    exemplars = exemplars_for(pool.assign(body=pool["reading"]), 4, 1337)
    prompt = turn1_prompt("wearable_stress", "WEARABLE_QUERY", "minimal", exemplars)
    assert rows[0]["prompt_sha256"] == prompt_sha256(prompt)
    assert "WEARABLE_QUERY" in prompt
    assert all(item["body"].startswith("WESAD_") for item in exemplars)
    examples = prompt.split("WEARABLE_QUERY")[0]
    assert "f01" not in examples


def test_constant_sweep_cannot_write_the_official_lock(tmp_path):
    with pytest.raises(ValueError, match="vllm"):
        official_lock_allowed("constant", tmp_path / "frozen_prompts_phase2.lock.yaml")
    official_lock_allowed("constant", tmp_path / "lock.yaml")
