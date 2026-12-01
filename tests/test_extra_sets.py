"""Segment rules for the three added datasets. No full recording required."""

from __future__ import annotations

import numpy as np

from physio_placebo.data.clas import label_for_block, ppg_names, recording_for_block
from physio_placebo.data.empatica_e4stress import TIMED_END_S, prefix_segments, recording_from_bvp
from physio_placebo.data.stress_predict import segments_from_seconds
from physio_placebo.data.windows import cut_windows


def test_stress_predict_runs_follow_the_binary_file():
    times = np.array([100, 101, 102, 103, 104])
    labels = np.array([0, 0, 1, 1, 0])
    spans = segments_from_seconds(times, labels, origin=100)
    assert [(s.start_s, s.end_s, s.label) for s in spans] == [
        (0.0, 2.0, 0),
        (2.0, 4.0, 1),
        (4.0, 5.0, 0),
    ]


def test_e4_timed_prefix_matches_the_paper_and_stops_at_27_minutes():
    spans = prefix_segments()
    assert spans[0].name == "baseline" and spans[0].label == 0 and spans[0].end_s == 180
    assert spans[-1].end_s == TIMED_END_S == 1620
    assert [s.label for s in spans] == [0, 1, 0, 1, 0, 1, 0]
    # A short recording still cuts the baseline. Nothing is labeled past 27 min.
    fs = 64.0
    values = np.zeros(int(200 * fs))
    windows = cut_windows("empatica_e4stress", "subject_01", [recording_from_bvp(values, fs)], 60, 30)
    assert set(windows.y.tolist()) == {0}
    assert windows.n_windows == 5


def test_w3_sitting_still_is_the_only_rest_span():
    from physio_placebo.data.w3_ppg import rest_segments

    times = np.array([0.0, 10.0, 20.0, 80.0, 90.0])
    activities = np.array(["pre-task", "still", "still", "still", "walking"])
    spans = rest_segments(times, activities)
    assert len(spans) == 1
    assert spans[0].label == 0
    assert spans[0].start_s == 10.0
    assert spans[0].end_s == 80.0


def test_clas_block_1_does_not_match_block_12():
    names = [
        "CLAS/Participants/Part1/by_block/1_gsr_ppg_.csv",
        "CLAS/Participants/Part1/by_block/12_gsr_ppg_.csv",
        "CLAS/Participants/Part1/by_block/2_gsr_ppg_mathtest.csv",
    ]
    assert ppg_names(names, "Part1", "1") == [names[0]]
    assert ppg_names(names, "Part1", "2") == [names[2]]
    assert ppg_names(names, "Part1", "12") == [names[1]]


def test_w3_sex_is_scored_and_skin_stays_descriptive():
    import pandas as pd

    from physio_placebo.stats.fairness import w3_group_tables

    subjects = [f"f{i}" for i in range(12)] + [f"m{i}" for i in range(10)]
    frame = pd.DataFrame(
        {
            "subject": subjects,
            "y": [0] * len(subjects),
            "yhat": [1] * 4 + [0] * 8 + [1] * 1 + [0] * 9,
            "p": [0.7] * len(subjects),
        }
    )
    info = pd.DataFrame(
        {
            "subject_id": subjects,
            "sex": ["F"] * 12 + ["M"] * 10,
            "skin_phototype": ["Type III"] * 12 + ["Type I"] * 6 + ["Type II"] * 4,
        }
    )
    tables = w3_group_tables(frame, info)
    assert tables["unmatched_rows"] == 0
    assert tables["sex"]["descriptive_only"] is False
    assert tables["sex"]["groups"]["F"]["n_subjects"] == 12
    assert tables["sex"]["groups"]["M"]["n_subjects"] == 10
    assert tables["skin"]["descriptive_only"] is True
    assert tables["skin"]["small_groups"] == ["Type I", "Type II"]
    assert tables["sex"]["groups"]["F"]["stress_call_rate"] == 4 / 12


def test_w3_skin_marks_a_group_under_ten_people():
    import pandas as pd

    from physio_placebo.stats.fairness import w3_group_tables

    subjects = [f"s{i}" for i in range(15)]
    frame = pd.DataFrame(
        {
            "subject": subjects,
            "y": [0] * 15,
            "yhat": [0] * 15,
            "p": [0.2] * 15,
        }
    )
    info = pd.DataFrame(
        {
            "subject_id": subjects + ["missing"],
            "sex": ["F"] * 10 + ["M"] * 5 + ["F"],
            "skin_phototype": ["Type III"] * 10 + ["Type IV"] * 5 + ["Type VI"],
        }
    )
    tables = w3_group_tables(frame, info)
    assert tables["skin"]["descriptive_only"] is True
    assert tables["skin"]["small_groups"] == ["Type IV"]
    assert tables["sex"]["descriptive_only"] is True
    assert tables["unmatched_rows"] == 0


def test_transfer_macros_do_not_reuse_a_name():
    import importlib.util
    from pathlib import Path

    path = Path(__file__).resolve().parents[1] / "scripts" / "phase2_numbers.py"
    spec = importlib.util.spec_from_file_location("phase2_numbers", path)
    module = importlib.util.module_from_spec(spec)
    assert spec.loader is not None
    spec.loader.exec_module(module)
    prefixes = {"llama31_8b": "Llama", "qwen25_3b": "QwenSmall"}

    def run(model: str, f1: float) -> dict:
        return {
            "config": {"experiment": "transfer", "model": model, "dataset": "wearable_stress"},
            "summary": {"macro_f1": f1, "n": 10, "stress_call_rate": 0.5},
        }

    lines = module.transfer_macro_lines(
        [run("llama31_8b", 0.096), run("qwen25_3b", 0.4), run("llama31_8b", 0.111)],
        prefixes,
    )
    text = "\n".join(lines)
    assert text.count(r"\newcommand{\PhaseTwoWearableStressFone}") == 1
    assert r"\newcommand{\PhaseTwoWearableStressFone}{0.111}" in text
    assert r"\newcommand{\PhaseTwoLlamaWearableStressFone}{0.111}" in text
    assert r"\newcommand{\PhaseTwoQwenSmallWearableStressFone}{0.400}" in text


def test_clas_maps_interactive_tests_to_stress_and_skips_video():
    assert label_for_block("Baseline") == 0
    assert label_for_block("Math Test") == 1
    assert label_for_block("Stroop Test") == 1
    assert label_for_block("IQ Test") == 1
    assert label_for_block("Video clip") is None
    samples = np.ones(int(256 * 90))
    recording = recording_for_block("Math Test", 1, samples)
    windows = cut_windows("clas", "Part1", [recording], 60, 30)
    assert windows.n_windows == 2
    assert set(windows.y.tolist()) == {1}
