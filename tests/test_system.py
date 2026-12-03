"""System tests: drive the real Streamlit app (app.py) as a user would.

Streamlit's AppTest runs app.py in-process and lets a test tick boxes, choose
options, upload files and record clips. YAMNet is replaced by a stand-in whose
scores each test chooses, so these tests run in CI and check the whole path
from input to displayed recommendation. test_system_model.py repeats the key
journeys with the real model.
"""

import base64
import builtins
import io
import os
from pathlib import Path

import numpy as np
import pytest
import soundfile as sf
import streamlit as st
from streamlit.testing.v1 import AppTest

import earitation.detector
import earitation.live_component
import earitation.model
from earitation.config import DEFAULT_CONFIG, PLAYLISTS
from earitation.detector import DETECTOR_CATEGORIES, OTHER
from earitation.predictions import FramePredictions

APP = str(Path(__file__).resolve().parent.parent / "app.py")
CLASS_NAMES = tuple(
    sorted({label for c in DEFAULT_CONFIG.categories for label in c.labels} | {"Speech", "Silence"})
)
NUM_FRAMES = 10


def wav_bytes(seconds=5.0, rate=16000, amplitude=0.1):
    """A tone. The stand-in model ignores its content, but its loudness is
    measured for real: amplitude 0.1 is about -23 dBFS, 0.5 about -9 dBFS."""
    t = np.arange(int(seconds * rate)) / rate
    buffer = io.BytesIO()
    sf.write(buffer, amplitude * np.sin(2 * np.pi * 440 * t), rate, format="WAV")
    return buffer.getvalue()


class FakeClassifier:
    """Stands in for YamnetClassifier. Each label scores 0.9 in the given frames."""

    frames_by_label: dict[str, list[int]] = {}
    calls = 0

    def __init__(self):
        self.class_names = CLASS_NAMES

    def classify(self, waveform):
        FakeClassifier.calls += 1
        scores = np.zeros((NUM_FRAMES, len(CLASS_NAMES)), dtype=np.float32)
        scores[:, CLASS_NAMES.index("Speech")] = 0.3
        for label, frames in FakeClassifier.frames_by_label.items():
            scores[frames, CLASS_NAMES.index(label)] = 0.9
        return FramePredictions(CLASS_NAMES, scores)

    def analyse(self, waveform):
        return self.classify(waveform), np.zeros((NUM_FRAMES, 1024), dtype=np.float32)


class FakeDetector:
    """Stands in for the trained detector. Each category scores 0.9 in the given frames."""

    classes = DETECTOR_CATEGORIES + (OTHER,)
    frames_by_category: dict[str, list[int]] = {}

    @classmethod
    def load(cls, path=None):
        return cls()

    def probabilities(self, embeddings):
        probs = np.zeros((len(embeddings), len(self.classes)))
        probs[:, -1] = 1.0
        for category, frames in FakeDetector.frames_by_category.items():
            probs[frames, :] = 0.0
            probs[frames, self.classes.index(category)] = 0.9
            probs[frames, -1] = 0.1
        return probs


class FakeListener:
    """Stands in for the browser's live listener: returns the latest piece set by
    the test, or None before listening starts."""

    piece = None
    kwargs = {}

    @staticmethod
    def listen(key, **kwargs):
        FakeListener.kwargs = kwargs
        return FakeListener.piece


def live_piece(seq, session="s1", data=None):
    return {"session": session, "seq": seq, "seconds": 10,
            "wav": base64.b64encode(data or wav_bytes(seconds=10)).decode()}


@pytest.fixture
def app(monkeypatch):
    monkeypatch.setattr(earitation.model, "YamnetClassifier", FakeClassifier)
    monkeypatch.setattr(earitation.detector, "FrameDetector", FakeDetector)
    monkeypatch.setattr(earitation.live_component, "listen", FakeListener.listen)
    FakeClassifier.frames_by_label = {}
    FakeClassifier.calls = 0
    FakeDetector.frames_by_category = {}
    FakeListener.piece = None
    FakeListener.kwargs = {}
    st.cache_resource.clear()
    at = AppTest.from_file(APP, default_timeout=30)
    at.run()
    yield at
    st.cache_resource.clear()


def consent(at):
    at.checkbox[0].check().run()
    return at


def upload(at, data=None, name="clip.wav"):
    at.file_uploader[0].upload(name, data or wav_bytes(), "audio/wav").run()
    return at


def radio(at, label):
    return next(r for r in at.radio if r.label == label)


def use_trained_detector(at):
    radio(at, "Detection method").set_value("Trained detector (experimental)").run()
    return at



def table_with(at, column):
    """The first table that has the given column (tables move as the layout changes)."""
    return next(t.value for t in at.table if column in t.value.columns)


def recommendation(at):
    texts = [s.value for s in at.success] + [i.value for i in at.info]
    return " ".join(texts)


# --- Before any audio (NFR4, NFR5, NFR6) -------------------------------------


def test_app_starts_without_errors(app):
    assert not app.exception
    assert app.title[0].value == "👂 Earitation"


def test_notice_and_disclaimer_are_shown_before_consent(app):
    assert "How your audio is handled" in app.info[0].value
    caption = " ".join(c.value for c in app.caption)
    assert "not medical advice" in caption
    assert "within the clip" in caption


def test_no_audio_input_is_offered_before_consent(app):
    assert not app.checkbox[0].value
    assert len(app.file_uploader) == 0
    assert len(app.audio_input) == 0
    assert not [r for r in app.radio if r.label == "Audio source"]


def test_consent_reveals_upload_by_default(app):
    consent(app)
    assert radio(app, "Audio source").value == "Upload a file"
    assert len(app.file_uploader) == 1


def test_microphone_option_reveals_recorder(app):
    consent(app)
    radio(app, "Audio source").set_value("Record with microphone").run()
    assert len(app.audio_input) == 1
    assert len(app.file_uploader) == 0


# --- Full journeys (FR1, FR4, FR7-FR10) --------------------------------------


def test_uploaded_recurring_typing_gets_gentle_instrumental(app):
    FakeClassifier.frames_by_label = {"Typing": [0, 2, 4, 6, 8]}
    upload(consent(app))
    assert not app.exception
    assert FakeClassifier.calls >= 1
    assert "Gentle instrumental audio" in recommendation(app)
    top_sounds = table_with(app, "Sound")
    assert len(top_sounds) == 5
    evidence = table_with(app, "Category")
    typing = evidence[evidence["Category"] == "Typing"].iloc[0]
    assert typing["Met the rule"] == "Yes"
    assert typing["Frames detected"] == f"5 of {NUM_FRAMES}"


def test_recorded_clip_is_analysed_like_an_upload(app):
    FakeClassifier.frames_by_label = {"Alarm": [1, 2, 3, 4, 5, 6]}
    consent(app)
    radio(app, "Audio source").set_value("Record with microphone").run()
    app.audio_input[0].upload("recording.wav", wav_bytes(), "audio/wav").run()
    assert not app.exception
    assert "Stronger masking audio" in recommendation(app)


def test_one_off_sound_is_ignored(app):
    FakeClassifier.frames_by_label = {"Bang": [3, 4]}
    upload(consent(app))
    assert "No intervention recommended" in recommendation(app)


def test_two_recurring_categories_get_general_focus(app):
    FakeClassifier.frames_by_label = {"Typing": [0, 1, 2, 3], "Bang": [5, 6, 7, 8]}
    upload(consent(app))
    assert "General focus audio" in recommendation(app)


@pytest.mark.parametrize(
    "frames_by_label, intervention_id",
    [
        ({"Typing": [0, 2, 4, 6, 8]}, "gentle_instrumental"),
        ({"Alarm": [1, 2, 3, 4, 5, 6]}, "stronger_masking"),
        ({"Typing": [0, 1, 2, 3], "Bang": [5, 6, 7, 8]}, "general_focus"),
    ],
)
def test_recommendation_links_to_its_spotify_playlist(app, frames_by_label, intervention_id):
    """FR14: the recommendation offers its configured playlist as a link."""
    FakeClassifier.frames_by_label = frames_by_label
    upload(consent(app))
    assert len(app.link_button) == 1
    playlist = PLAYLISTS[intervention_id]
    assert app.link_button[0].proto.url == playlist.url
    assert app.link_button[0].value == f"Open {playlist.name} in Spotify"


def test_no_playlist_link_without_a_recommendation(app):
    FakeClassifier.frames_by_label = {"Bang": [3, 4]}
    upload(consent(app))
    assert "No intervention recommended" in recommendation(app)
    assert len(app.link_button) == 0


# --- Simple actions with each recommendation (FR20) --------------------------


def actions_shown(at):
    """The text of the "Things you can do" list, or None if it is not shown."""
    return next(
        (m.value for m in at.markdown if m.value.startswith("**Things you can do**")), None
    )


@pytest.mark.parametrize(
    "frames_by_label, intervention_id",
    [
        ({"Typing": [0, 2, 4, 6, 8]}, "gentle_instrumental"),
        ({"Alarm": [1, 2, 3, 4, 5, 6]}, "stronger_masking"),
        ({"Typing": [0, 1, 2, 3], "Bang": [5, 6, 7, 8]}, "general_focus"),
    ],
)
def test_recommendation_suggests_its_actions(app, frames_by_label, intervention_id):
    """FR20: the recommendation lists its intervention's actions, in order."""
    FakeClassifier.frames_by_label = frames_by_label
    upload(consent(app))
    actions = DEFAULT_CONFIG.intervention(intervention_id).actions
    assert actions_shown(app) == "**Things you can do**\n\n" + "\n".join(
        f"- {action}" for action in actions
    )


def test_no_actions_without_a_recommendation(app):
    FakeClassifier.frames_by_label = {"Bang": [3, 4]}
    upload(consent(app))
    assert "No intervention recommended" in recommendation(app)
    assert actions_shown(app) is None


# --- Prompt when a recording is more disruptive than the last (FR15) ---------

PROMPT = "More disruptive than your last recording"


def test_more_disruptive_recording_prompts_a_switch(app):
    FakeClassifier.frames_by_label = {"Typing": [0, 2, 4, 6, 8]}
    upload(consent(app), name="first.wav")
    assert PROMPT not in recommendation(app)
    assert app.link_button[0].value == "Open Peaceful Piano in Spotify"
    FakeClassifier.frames_by_label = {"Alarm": [1, 2, 3, 4, 5, 6]}
    upload(app, name="second.wav")
    assert PROMPT in recommendation(app)
    assert "gentle instrumental audio; this one calls for stronger masking audio" in (
        recommendation(app)
    )
    assert app.link_button[0].value == "Switch to Brown Noise in Spotify"
    assert app.link_button[0].proto.url == PLAYLISTS["stronger_masking"].url


def test_less_disruptive_recording_gets_no_prompt(app):
    FakeClassifier.frames_by_label = {"Alarm": [1, 2, 3, 4, 5, 6]}
    upload(consent(app), name="first.wav")
    FakeClassifier.frames_by_label = {"Typing": [0, 2, 4, 6, 8]}
    upload(app, name="second.wav")
    assert PROMPT not in recommendation(app)
    assert app.link_button[0].value == "Open Peaceful Piano in Spotify"


def test_no_prompt_after_a_recording_with_no_recommendation(app):
    FakeClassifier.frames_by_label = {"Bang": [3, 4]}
    upload(consent(app), name="first.wav")
    FakeClassifier.frames_by_label = {"Alarm": [1, 2, 3, 4, 5, 6]}
    upload(app, name="second.wav")
    assert PROMPT not in recommendation(app)
    assert app.link_button[0].value == "Open Brown Noise in Spotify"


def test_changing_a_setting_does_not_compare_a_recording_with_itself(app):
    FakeClassifier.frames_by_label = {"Typing": [0, 2, 4, 6, 8], "Bang": [1, 3, 5]}
    upload(consent(app))
    assert "Gentle instrumental audio" in recommendation(app)
    frames_slider = next(s for s in app.slider if s.label == "Minimum frames detected")
    frames_slider.set_value(3).run()
    assert "General focus audio" in recommendation(app)
    assert PROMPT not in recommendation(app)
    assert app.link_button[0].value == "Open Deep Focus in Spotify"


# --- Listening live (FR16) ---------------------------------------------------


def listen_live(at):
    radio(consent(at), "Audio source").set_value("Listen live").run()
    return at


def test_live_mode_shows_nothing_until_listening_starts(app):
    listen_live(app)
    assert not app.exception
    assert FakeClassifier.calls == 0
    assert not [h for h in app.subheader if h.value == "Recommendation"]


def test_live_piece_is_analysed_while_listening(app):
    FakeClassifier.frames_by_label = {"Typing": [0, 2, 4, 6, 8]}
    listen_live(app)
    FakeListener.piece = live_piece(1)
    app.run()
    assert not app.exception
    assert "Gentle instrumental audio" in recommendation(app)
    assert "period 1" in " ".join(c.value for c in app.caption)
    assert len(app.get("audio")) == 0  # no player for live pieces


def test_more_disruptive_period_prompts_a_switch_while_listening(app):
    FakeClassifier.frames_by_label = {"Typing": [0, 2, 4, 6, 8]}
    listen_live(app)
    FakeListener.piece = live_piece(1)
    app.run()
    FakeClassifier.frames_by_label = {"Alarm": [1, 2, 3, 4, 5, 6]}
    FakeListener.piece = live_piece(2)
    app.run()
    assert "More disruptive than the previous 10 seconds" in recommendation(app)
    assert app.link_button[0].value == "Switch to Brown Noise in Spotify"


# --- Spotify for the first live recommendation (FR17) ------------------------

AUTO_OPEN = "Open Spotify automatically for the first recommendation"


def auto_open_toggle(at):
    return next(t for t in at.toggle if t.label == AUTO_OPEN)


def players(at):
    """Spotify players shown in the page (st.components.v1.iframe)."""
    return [e for e in at.get("iframe") if "open.spotify.com/embed/" in e.proto.src]


def test_auto_open_is_on_by_default(app):
    listen_live(app)
    assert auto_open_toggle(app).value is True
    assert FakeListener.kwargs["app_url"] is None  # nothing until a recommendation
    assert players(app) == []


def test_first_recommendation_shows_a_player_and_tries_the_spotify_app(app):
    listen_live(app)
    FakeListener.piece = live_piece(1)  # nothing recommended yet
    app.run()
    assert FakeListener.kwargs["app_url"] is None
    assert players(app) == []
    FakeClassifier.frames_by_label = {"Typing": [0, 2, 4, 6, 8]}
    FakeListener.piece = live_piece(2)
    app.run()
    assert not app.exception
    playlist = PLAYLISTS["gentle_instrumental"]
    assert FakeListener.kwargs["open_for"] == "s1"
    assert FakeListener.kwargs["app_url"] == playlist.app_url == (
        "spotify:playlist:" + playlist.url.rsplit("/", 1)[1]
    )
    assert [e.proto.src for e in players(app)] == [playlist.embed_url]


def test_later_recommendations_keep_the_first_player(app):
    FakeClassifier.frames_by_label = {"Typing": [0, 2, 4, 6, 8]}
    listen_live(app)
    FakeListener.piece = live_piece(1)
    app.run()
    FakeClassifier.frames_by_label = {"Alarm": [1, 2, 3, 4, 5, 6]}
    FakeListener.piece = live_piece(2)
    app.run()
    assert [e.proto.src for e in players(app)] == [PLAYLISTS["gentle_instrumental"].embed_url]
    assert FakeListener.kwargs["app_url"] == PLAYLISTS["gentle_instrumental"].app_url
    assert "More disruptive than the previous 10 seconds" in recommendation(app)


def test_a_new_listening_session_gets_its_own_first_recommendation(app):
    FakeClassifier.frames_by_label = {"Typing": [0, 2, 4, 6, 8]}
    listen_live(app)
    FakeListener.piece = live_piece(1)
    app.run()
    FakeClassifier.frames_by_label = {"Alarm": [1, 2, 3, 4, 5, 6]}
    FakeListener.piece = live_piece(1, session="s2")
    app.run()
    assert FakeListener.kwargs["open_for"] == "s2"
    assert FakeListener.kwargs["app_url"] == PLAYLISTS["stronger_masking"].app_url


def test_turning_auto_open_off_sends_nothing_and_shows_no_player(app):
    FakeClassifier.frames_by_label = {"Typing": [0, 2, 4, 6, 8]}
    listen_live(app)
    auto_open_toggle(app).set_value(False).run()
    FakeListener.piece = live_piece(1)
    app.run()
    assert "Gentle instrumental audio" in recommendation(app)
    assert FakeListener.kwargs["app_url"] is None
    assert players(app) == []


def test_bad_live_piece_shows_an_error_and_no_results(app):
    listen_live(app)
    FakeListener.piece = {"session": "s1", "seq": 1, "wav": "not base64!"}
    app.run()
    assert app.error
    assert FakeClassifier.calls == 0


def test_explanation_is_shown_with_the_decision(app):
    FakeClassifier.frames_by_label = {"Typing": [0, 2, 4, 6, 8]}
    upload(consent(app))
    text = " ".join(m.value for m in app.markdown)
    assert f"Typing was detected in 5 of {NUM_FRAMES} analysis frames in this clip" in text
    assert "peak 0.90 for 'Typing'" in text


# --- Settings (FR5) ----------------------------------------------------------


def test_raising_minimum_frames_changes_the_decision(app):
    FakeClassifier.frames_by_label = {"Typing": [0, 2, 4, 6, 8]}
    upload(consent(app))
    assert "Gentle instrumental audio" in recommendation(app)
    frames_slider = next(s for s in app.slider if s.label == "Minimum frames detected")
    frames_slider.set_value(6).run()
    assert "No intervention recommended" in recommendation(app)


def test_raising_the_score_threshold_changes_the_decision(app):
    FakeClassifier.frames_by_label = {"Typing": [0, 2, 4, 6, 8]}
    upload(consent(app))
    threshold = next(s for s in app.slider if s.label == "Score threshold")
    threshold.set_value(0.95).run()
    assert "No intervention recommended" in recommendation(app)


def test_deselecting_a_category_stops_it_triggering(app):
    FakeClassifier.frames_by_label = {"Typing": [0, 2, 4, 6, 8]}
    upload(consent(app))
    categories = app.multiselect[0]
    categories.set_value([c for c in categories.value if c != "Typing"]).run()
    assert "No intervention recommended" in recommendation(app)


# --- Bad input (FR2) ---------------------------------------------------------


def test_corrupt_upload_shows_an_error_and_no_results(app):
    upload(consent(app), data=b"this is not audio", name="broken.wav")
    assert not app.exception
    assert len(app.error) == 1
    assert FakeClassifier.calls == 0
    assert all(h.value != "Recommendation" for h in app.subheader)


# --- Loud speech (FR12) ------------------------------------------------------


def test_loud_speech_gets_stronger_masking(app):
    FakeClassifier.frames_by_label = {"Speech": [0, 1, 2, 3, 4, 5]}
    upload(consent(app), data=wav_bytes(amplitude=0.5))
    assert "Stronger masking audio" in recommendation(app)
    text = " ".join(m.value for m in app.markdown)
    assert "-20 dBFS" in text


def test_quiet_speech_is_ignored(app):
    FakeClassifier.frames_by_label = {"Speech": [0, 1, 2, 3, 4, 5]}
    upload(consent(app), data=wav_bytes(amplitude=0.01))
    assert "No intervention recommended" in recommendation(app)


def test_background_speech_below_the_speech_threshold_is_ignored(app):
    # The stand-in scores Speech 0.3 in every frame: above the global 0.2
    # threshold but below speech's own 0.6, so even loud audio does not trigger.
    upload(consent(app), data=wav_bytes(amplitude=0.5))
    assert "No intervention recommended" in recommendation(app)


def test_raising_the_speech_loudness_setting_changes_the_decision(app):
    FakeClassifier.frames_by_label = {"Speech": [0, 1, 2, 3, 4, 5]}
    upload(consent(app), data=wav_bytes(amplitude=0.5))
    assert "Stronger masking audio" in recommendation(app)
    loudness = next(s for s in app.slider if "minimum loudness" in s.label)
    loudness.set_value(-3).run()
    assert "No intervention recommended" in recommendation(app)


# --- Trained detector (FR13) -------------------------------------------------


def test_labels_are_the_default_detection_method(app):
    assert radio(app, "Detection method").value == "YAMNet labels"


def test_trained_detector_drives_its_categories(app):
    FakeDetector.frames_by_category = {"clicking": [0, 2, 4, 6, 8]}
    use_trained_detector(consent(app))
    upload(app)
    assert not app.exception
    assert "Gentle instrumental audio" in recommendation(app)
    evidence = table_with(app, "Category")
    clicking = evidence[evidence["Category"] == "Clicking and ticking"].iloc[0]
    assert clicking["Peak label"] == "Trained detector: clicking"
    assert clicking["Frames detected"] == f"5 of {NUM_FRAMES}"
    assert any("trained detector" in c.value for c in app.caption)


def test_trained_mode_ignores_yamnet_labels_for_its_categories(app):
    FakeClassifier.frames_by_label = {"Typing": [0, 2, 4, 6, 8]}  # YAMNet hears typing
    use_trained_detector(consent(app))
    upload(app)
    assert "No intervention recommended" in recommendation(app)


def test_trained_mode_keeps_yamnet_labels_for_chewing(app):
    FakeClassifier.frames_by_label = {"Chewing, mastication": [0, 2, 4, 6, 8]}
    use_trained_detector(consent(app))
    upload(app)
    assert "Gentle instrumental audio" in recommendation(app)


def test_top_sounds_table_lists_only_yamnet_labels(app):
    FakeDetector.frames_by_category = {"alarms": list(range(NUM_FRAMES))}
    use_trained_detector(consent(app))
    upload(app)
    assert not any(s.startswith("Trained detector") for s in table_with(app, "Sound")["Sound"])


# --- Labels the model lacks (FR11) -------------------------------------------


def test_label_missing_from_the_model_is_shown_as_a_warning(app, monkeypatch):
    reduced = tuple(name for name in CLASS_NAMES if name != "Ringtone")
    monkeypatch.setitem(globals(), "CLASS_NAMES", reduced)
    FakeClassifier.frames_by_label = {"Typing": [0, 2, 4, 6, 8]}
    upload(consent(app))
    assert not app.exception
    assert "Gentle instrumental audio" in recommendation(app)
    warnings = " ".join(w.value for w in app.warning)
    assert "'Ringtone'" in warnings and "not a YAMNet label" in warnings


# --- Privacy (NFR1) ----------------------------------------------------------


def test_analysis_writes_no_files(app, monkeypatch):
    written = []
    real_open, real_os_open = builtins.open, os.open

    def recording_open(file, mode="r", *args, **kwargs):
        if any(flag in mode for flag in "wax+"):
            written.append(str(file))
        return real_open(file, mode, *args, **kwargs)

    def recording_os_open(path, flags, *args, **kwargs):
        if flags & (os.O_WRONLY | os.O_RDWR | os.O_CREAT):
            written.append(str(path))
        return real_os_open(path, flags, *args, **kwargs)

    consent(app)
    monkeypatch.setattr(builtins, "open", recording_open)
    monkeypatch.setattr(os, "open", recording_os_open)
    FakeClassifier.frames_by_label = {"Typing": [0, 2, 4, 6, 8]}
    upload(app)
    monkeypatch.undo()
    assert "Gentle instrumental audio" in recommendation(app)
    assert written == []


# --- Sound over time and Your session ----------------------------------------


def expanders(at):
    return {e.label: e for e in at.expander}


def charts(element):
    """The Altair charts inside an element, each as (alt text, its data tables)."""
    from streamlit.dataframe_util import convert_arrow_bytes_to_pandas_df

    return [
        (c.proto.alt, [convert_arrow_bytes_to_pandas_df(d.data.data) for d in c.proto.datasets])
        for c in element.get("vega_lite_chart")
    ]


def analysed(at):
    return next(m for m in at.metric if m.label == "Recordings and live periods analysed").value


def test_results_offer_sound_over_time_then_your_session_closed(app):
    FakeClassifier.frames_by_label = {"Typing": [0, 2, 4, 6, 8]}
    upload(consent(app))
    assert not app.exception
    assert list(expanders(app)) == ["Sound over time", "Your session"]
    assert not any(e.proto.expanded for e in app.expander)


def test_sound_over_time_charts_scores_and_loudness(app):
    FakeClassifier.frames_by_label = {"Typing": [0, 2, 4, 6, 8]}
    upload(consent(app))
    (score_alt, score_data), (level_alt, level_data) = charts(expanders(app)["Sound over time"])
    assert "score" in score_alt and "loudness" in level_alt
    frames = next(d for d in score_data if "category" in d)
    typing = frames[frames["category"] == "Typing"]
    assert len(typing) == NUM_FRAMES
    assert typing["counted"].sum() == 5
    assert typing["seconds"].max() == pytest.approx((NUM_FRAMES - 1) * 0.48)
    thresholds = next(d for d in score_data if "label" in d)
    assert thresholds["label"].tolist() == ["Threshold 0.20", "Loud speech threshold 0.60"]
    levels = next(d for d in level_data if "seconds" in d)
    assert len(levels) == NUM_FRAMES
    minimum = next(d for d in level_data if "label" in d)
    assert minimum["label"].tolist() == ["Loud speech minimum -20 dBFS"]


def test_sound_over_time_follows_the_trained_detector(app):
    FakeDetector.frames_by_category = {"clicking": [0, 2, 4, 6, 8]}
    use_trained_detector(consent(app))
    upload(app)
    (_, score_data), _ = charts(expanders(app)["Sound over time"])
    frames = next(d for d in score_data if "category" in d)
    clicking = frames[frames["category"] == "Clicking and ticking"]
    assert clicking["counted"].sum() == 5
    assert clicking["threshold"].unique().tolist() == [0.5]


def test_sound_over_time_without_categories_says_so(app):
    upload(consent(app))
    app.multiselect[0].set_value([]).run()
    assert not app.exception
    captions = " ".join(c.value for c in expanders(app)["Sound over time"].caption)
    assert "No sound categories are selected" in captions


def test_your_session_counts_each_recording_once(app):
    FakeClassifier.frames_by_label = {"Typing": [0, 2, 4, 6, 8]}
    upload(consent(app), name="first.wav")
    assert analysed(app) == "1"
    FakeClassifier.frames_by_label = {"Typing": [0, 2, 4, 6, 8], "Alarm": [1, 3, 5, 7]}
    upload(app, name="second.wav")
    assert analysed(app) == "2"
    frames_slider = next(s for s in app.slider if s.label == "Minimum frames detected")
    frames_slider.set_value(5).run()  # re-analyses second.wav: Alarm no longer counts
    assert analysed(app) == "2"
    session = expanders(app)["Your session"]
    recommendations, sounds = (t.value for t in session.table)
    assert recommendations.to_dict("records") == [
        {"Recommendation": "Gentle instrumental audio", "Times": 2}
    ]
    assert sounds.values.tolist() == [["Typing", 2]]
    [(_, [history])] = charts(session)
    assert history["strength"].tolist() == [1, 1]


def test_your_session_charts_strength_in_order(app):
    FakeClassifier.frames_by_label = {"Bang": [3, 4]}
    upload(consent(app), name="first.wav")
    FakeClassifier.frames_by_label = {"Typing": [0, 2, 4, 6, 8]}
    upload(app, name="second.wav")
    FakeClassifier.frames_by_label = {"Typing": [0, 1, 2, 3], "Bang": [5, 6, 7, 8]}
    upload(app, name="third.wav")
    [(alt_text, [history])] = charts(expanders(app)["Your session"])
    assert "strength" in alt_text
    assert history["strength"].tolist() == [0, 1, 3]
    assert history["recommendation"].tolist() == [
        "No intervention", "Gentle instrumental audio", "General focus audio"
    ]
    assert history["sounds"].tolist() == ["None", "Typing", "Typing, Banging and knocking"]


def test_your_session_counts_live_periods(app):
    FakeClassifier.frames_by_label = {"Typing": [0, 2, 4, 6, 8]}
    listen_live(app)
    FakeListener.piece = live_piece(1)
    app.run()
    FakeListener.piece = live_piece(2)
    app.run()
    assert not app.exception
    assert analysed(app) == "2"
