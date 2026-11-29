"""Data and charts for "Sound over time" and "Your session". Uses hand-written
scores and configurations, so no model or Streamlit is needed."""

import json

import numpy as np
import pytest

from sensoryaware import visuals
from sensoryaware.config import DEFAULT_CONFIG
from sensoryaware.decision import EngineConfig, Intervention, SoundCategory, decide
from sensoryaware.predictions import FramePredictions
from sensoryaware.visuals import RecordingSummary

CLASS_NAMES = ("Clicking", "Tick", "Bang", "Speech", "Silence")

GENTLE = Intervention("gentle_instrumental", "Gentle instrumental", "Soft music")
MASKING = Intervention("stronger_masking", "Stronger masking", "Broadband masking")
FOCUS = Intervention("general_focus", "General focus", "Focus audio")

CLICKING = SoundCategory("clicking", "Clicking", ("Clicking", "Tick"), GENTLE.id)
BANGING = SoundCategory("banging", "Banging", ("Bang", "Not a YAMNet label"), MASKING.id)
SPEECH = SoundCategory(
    "speech", "Loud speech", ("Speech",), MASKING.id, min_score=0.6, min_level_db=-20.0
)


def config(**overrides):
    settings = dict(
        categories=(CLICKING, BANGING, SPEECH),
        interventions=(GENTLE, MASKING, FOCUS),
        multi_category_intervention=FOCUS.id,
        min_score=0.5,
        min_frames=3,
    )
    settings.update(overrides)
    return EngineConfig(**settings)


def predictions(num_frames=6, levels=None, **scores_by_label):
    """Each keyword gives a label's score in every frame."""
    scores = np.zeros((num_frames, len(CLASS_NAMES)), dtype=np.float32)
    for label, values in scores_by_label.items():
        scores[:, CLASS_NAMES.index(label)] = values
    levels = None if levels is None else np.asarray(levels, dtype=float)
    return FramePredictions(CLASS_NAMES, scores, levels)


def rows(table, category):
    return table[table["category"] == category].reset_index(drop=True)


# --- Sound over time --------------------------------------------------------


def test_frames_are_placed_every_0_48_seconds():
    table = visuals.category_scores(predictions(num_frames=4), config())
    assert rows(table, "Clicking")["seconds"].tolist() == pytest.approx([0, 0.48, 0.96, 1.44])


def test_category_score_is_the_highest_of_its_labels():
    table = visuals.category_scores(
        predictions(Clicking=[0.1, 0.7, 0.2, 0, 0, 0], Tick=[0.3, 0.2, 0.6, 0, 0, 0]), config()
    )
    assert rows(table, "Clicking")["score"].tolist() == pytest.approx([0.3, 0.7, 0.6, 0, 0, 0])


def test_frames_counted_use_the_category_threshold_inclusive():
    table = visuals.category_scores(predictions(Clicking=[0.49, 0.5, 0.9, 0, 0, 0]), config())
    clicking = rows(table, "Clicking")
    assert clicking["threshold"].unique().tolist() == [0.5]
    assert clicking["counted"].tolist() == [False, True, True, False, False, False]


def test_loud_speech_counts_only_confident_and_loud_frames():
    levels = [-10, -10, -30, -10, -30, -10]
    table = visuals.category_scores(
        predictions(levels=levels, Speech=[0.9, 0.5, 0.9, 0.7, 0.2, 0.6]), config()
    )
    speech = rows(table, "Loud speech")
    assert speech["threshold"].unique().tolist() == [0.6]
    assert speech["counted"].tolist() == [True, False, False, True, False, True]


def test_loud_speech_counts_nothing_without_loudness_levels():
    table = visuals.category_scores(predictions(Speech=[0.9] * 6), config())
    assert not rows(table, "Loud speech")["counted"].any()


def test_category_without_known_labels_is_left_out():
    unknown = SoundCategory("x", "Unknown", ("Not a YAMNet label",), GENTLE.id)
    table = visuals.category_scores(predictions(), config(categories=(CLICKING, unknown)))
    assert table["category"].unique().tolist() == ["Clicking"]


def test_no_categories_or_no_frames_give_an_empty_table():
    assert visuals.category_scores(predictions(), config(categories=())).empty
    assert visuals.category_scores(predictions(num_frames=0), config()).empty


@pytest.mark.parametrize(
    "scores",
    [
        dict(Clicking=[0.9, 0.1, 0.6, 0.6, 0.0, 0.5], Bang=[0.5, 0.5, 0.2, 0.0, 0.9, 0.0]),
        dict(Tick=[0.5] * 6, Speech=[0.9, 0.9, 0.9, 0.1, 0.9, 0.9]),
    ],
)
def test_counted_frames_agree_with_the_decision_engine(scores):
    """The dots on the chart are the frames the rule counted."""
    clip = predictions(levels=[-10, -30, -10, -10, -10, -30], **scores)
    table = visuals.category_scores(clip, config())
    for item in decide(clip, config()).evidence:
        assert int(rows(table, item.category)["counted"].sum()) == item.frames_detected


def test_trained_detector_labels_are_scored_like_any_other():
    names = ("Trained detector: clicking", "Clicking")
    scores = np.array([[0.8, 0.1], [0.2, 0.9]], dtype=np.float32)
    trained = SoundCategory("clicking", "Clicking", (names[0],), GENTLE.id, min_score=0.5)
    table = visuals.category_scores(
        FramePredictions(names, scores), config(categories=(trained,))
    )
    assert table["score"].tolist() == pytest.approx([0.8, 0.2])
    assert table["counted"].tolist() == [True, False]


def test_one_threshold_line_when_all_categories_share_it():
    table = visuals.category_scores(predictions(), config(categories=(CLICKING, BANGING)))
    lines = visuals.threshold_lines(table)
    assert lines.to_dict("records") == [{"threshold": 0.5, "label": "Threshold 0.50"}]


def test_a_category_with_its_own_threshold_gets_its_own_named_line():
    lines = visuals.threshold_lines(visuals.category_scores(predictions(), config()))
    assert sorted(lines.to_dict("records"), key=lambda r: r["threshold"]) == [
        {"threshold": 0.5, "label": "Threshold 0.50"},
        {"threshold": 0.6, "label": "Loud speech threshold 0.60"},
    ]


def test_frame_levels_and_loudness_minimums():
    levels = visuals.frame_levels(predictions(num_frames=2, levels=[-12.5, -40]))
    assert levels.to_dict("list") == {"seconds": [0, 0.48], "level_db": [-12.5, -40]}
    assert visuals.frame_levels(predictions()).empty
    minimums = visuals.loudness_minimums(config())
    assert minimums.to_dict("records") == [
        {"level_db": -20.0, "label": "Loud speech minimum -20 dBFS"}
    ]
    assert visuals.loudness_minimums(config(categories=(CLICKING,))).empty


def chart_spec(chart):
    return json.dumps(chart.to_dict())


def test_score_chart_marks_counted_frames_and_draws_dashed_thresholds():
    table = visuals.category_scores(predictions(Clicking=[0.9] * 6), config())
    spec = chart_spec(visuals.score_chart(table))
    assert '"filter": "datum.counted"' in spec
    assert '"strokeDash": [4, 4]' in spec
    assert "Threshold 0.50" in spec and "Loud speech threshold 0.60" in spec


def test_category_colours_follow_the_category_not_its_rank():
    full = visuals._category_colours(["Typing", "Clicking and ticking", "Loud speech"], dark=False)
    fewer = visuals._category_colours(["Loud speech"], dark=False)
    assert full[0] == ["Clicking and ticking", "Typing", "Loud speech"]
    assert dict(zip(*full))["Loud speech"] == dict(zip(*fewer))["Loud speech"]
    assert visuals._category_colours(["Typing"], dark=True)[1] == [visuals.SERIES["dark"][1]]


def test_loudness_chart_is_a_separate_single_axis_chart():
    clip = predictions(num_frames=3, levels=[-30, -15, -100])
    chart = visuals.loudness_chart(visuals.frame_levels(clip), visuals.loudness_minimums(config()))
    spec = chart.to_dict()
    assert "level_db" in chart_spec(chart) and "score" not in chart_spec(chart)
    assert "resolve" not in spec  # no second y-axis
    assert '"domain": [-100.0, 0]' in chart_spec(chart)


# --- Your session -----------------------------------------------------------


def summary(intervention_id=None, triggered=(), level=None):
    return RecordingSummary(intervention_id, tuple(triggered), level)


def test_summary_keeps_only_derived_values():
    clip = predictions(levels=[-10, -20, -30, -40, -50, -60], Clicking=[0.9] * 6)
    result = visuals.summarise_recording(decide(clip, config()), clip)
    assert result == RecordingSummary(GENTLE.id, ("Clicking",), -35.0)


def test_summary_without_loudness_or_recommendation():
    clip = predictions()
    assert visuals.summarise_recording(decide(clip, config()), clip) == summary()


def test_strength_follows_the_escalation_order():
    assert [visuals.strength(i) for i in (None, GENTLE.id, MASKING.id, FOCUS.id)] == [0, 1, 2, 3]
    assert visuals.strength_names(DEFAULT_CONFIG) == [
        "No intervention",
        "Gentle instrumental audio",
        "Stronger masking audio",
        "General focus audio",
    ]


def test_session_history_lists_recordings_in_order():
    history = visuals.session_history(
        [summary(GENTLE.id, ["Clicking"], -30.4), summary(), summary(FOCUS.id, ["A", "B"])],
        config(),
    )
    assert history.to_dict("records") == [
        {"number": 1, "strength": 1, "recommendation": "Gentle instrumental",
         "sounds": "Clicking", "median_level": "-30 dBFS"},
        {"number": 2, "strength": 0, "recommendation": "No intervention",
         "sounds": "None", "median_level": "Not measured"},
        {"number": 3, "strength": 3, "recommendation": "General focus",
         "sounds": "A, B", "median_level": "Not measured"},
    ]


def test_recommendation_counts_weakest_first_and_only_those_seen():
    counts = visuals.recommendation_counts(
        [summary(FOCUS.id), summary(), summary(FOCUS.id), summary(GENTLE.id)], config()
    )
    assert counts.to_dict("records") == [
        {"Recommendation": "No intervention", "Times": 1},
        {"Recommendation": "Gentle instrumental", "Times": 1},
        {"Recommendation": "General focus", "Times": 2},
    ]


def test_category_counts_most_frequent_first():
    counts = visuals.category_counts(
        [summary(FOCUS.id, ["Typing", "Banging"]), summary(GENTLE.id, ["Typing"]), summary()]
    )
    assert counts.values.tolist() == [["Typing", 2], ["Banging", 1]]
    assert visuals.category_counts([summary()]).empty


def test_empty_session_gives_empty_tables():
    assert visuals.session_history([], config()).empty
    assert visuals.recommendation_counts([], config()).empty


def test_strength_chart_labels_levels_by_name():
    history = visuals.session_history([summary(), summary(MASKING.id)], DEFAULT_CONFIG)
    spec = chart_spec(visuals.strength_chart(history, DEFAULT_CONFIG))
    assert "Stronger masking audio" in spec and "No intervention" in spec
    assert '"values": [0, 1, 2, 3]' in spec


def test_visuals_module_loads_neither_the_interface_nor_the_ml_framework():
    from test_architecture import modules_loaded_by

    assert not modules_loaded_by("sensoryaware.visuals") & {"streamlit", "tensorflow", "tensorflow_hub"}
