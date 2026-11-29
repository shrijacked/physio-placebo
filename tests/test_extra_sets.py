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


def test_clas_block_1_does_not_match_block_12():
    names = [
        "CLAS/Participants/Part1/by_block/1_gsr_ppg_.csv",
        "CLAS/Participants/Part1/by_block/12_gsr_ppg_.csv",
        "CLAS/Participants/Part1/by_block/2_gsr_ppg_mathtest.csv",
    ]
    assert ppg_names(names, "Part1", "1") == [names[0]]
    assert ppg_names(names, "Part1", "2") == [names[2]]
    assert ppg_names(names, "Part1", "12") == [names[1]]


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
