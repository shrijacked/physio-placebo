"""Tag spans for the PhysioNet wearable stress set. No full download."""

from __future__ import annotations

from physio_placebo.data.wearable_stress import segments_from_tags, shift_segments, version_for


def test_version_follows_the_subject_id():
    assert version_for("S01") == "v1"
    assert version_for("f01") == "v2"


def test_v1_stress_spans_match_the_notebook():
    # Thirteen button presses plus the inserted session start: indexes 0..13.
    tags = [float(i * 100) for i in range(14)]
    segments = segments_from_tags(tags, "v1")
    stress = [(s.name, s.start_s, s.end_s, s.label) for s in segments if s.label == 1]
    assert stress == [
        ("stroop", 300.0, 400.0, 1),
        ("tmct", 500.0, 600.0, 1),
        ("real_opinion", 700.0, 800.0, 1),
        ("opposite_opinion", 900.0, 1000.0, 1),
        ("subtract", 1100.0, 1200.0, 1),
    ]
    assert any(s.label == 0 and s.name == "gap_0" for s in segments)


def test_a_temperature_clock_that_starts_later_clips_the_first_span():
    spans = segments_from_tags([float(i * 100) for i in range(14)], "v1")
    shifted = shift_segments(spans, -50)
    assert shifted[0].start_s == 0.0
    assert shifted[0].end_s == 50.0
    assert shifted[0].label == 0


def test_v2_has_no_stroop_span():
    tags = [float(i * 100) for i in range(11)]
    names = [s.name for s in segments_from_tags(tags, "v2") if s.label == 1]
    assert names == ["tmct", "real_opinion", "opposite_opinion", "subtract"]
