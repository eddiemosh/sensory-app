"""Earitation demonstration. Run with: streamlit run app.py"""

import dataclasses
import io
import sys
from pathlib import Path

import streamlit as st
import streamlit.components.v1 as components

sys.path.insert(0, str(Path(__file__).resolve().parent / "src"))

from earitation import live_component, visuals  # noqa: E402
from earitation.audio import AudioLoadError, frame_levels_db, load_audio  # noqa: E402
from earitation.config import DEFAULT_CONFIG, PLAYLISTS, is_stronger  # noqa: E402
from earitation.decision import decide  # noqa: E402
from earitation.detector import (  # noqa: E402
    FrameDetector,
    add_detector_scores,
    use_trained_detector,
)
from earitation.live import LIVE_SECONDS, LivePieceError, parse_piece  # noqa: E402
from earitation.model import YamnetClassifier  # noqa: E402

LABELS = "YAMNet labels"
TRAINED = "Trained detector (experimental)"
UPLOAD, RECORD, LIVE = "Upload a file", "Record with microphone", "Listen live"


@st.cache_resource(show_spinner="Loading YAMNet...")
def get_classifier() -> YamnetClassifier:
    return YamnetClassifier()


@st.cache_resource(show_spinner="Loading the trained detector...")
def get_detector() -> FrameDetector:
    return FrameDetector.load()


def build_config():
    st.sidebar.header("Your settings")
    method = st.sidebar.radio(
        "Detection method",
        [LABELS, TRAINED],
        help="YAMNet labels: named sound labels from Google's pretrained model. "
        "Trained detector: a model trained for this app on the ESC-50 dataset; it "
        "finds clicks far more often but has been tried on only a few real "
        "recordings, and never on music. It covers clicking, typing, banging and "
        "alarms; chewing and loud speech always use YAMNet labels. ESC-50 is "
        "licensed for non-commercial use only.",
    )
    base = use_trained_detector(DEFAULT_CONFIG) if method == TRAINED else DEFAULT_CONFIG
    by_name = {category.name: category for category in base.categories}
    selected = st.sidebar.multiselect(
        "Sounds that distract you", list(by_name), default=list(by_name)
    )
    own_thresholds = ", ".join(
        f"{c.name} ({c.min_score:.2f})"
        for c in base.categories
        if c.min_score is not None
    )
    min_score = st.sidebar.slider(
        "Score threshold",
        0.05,
        1.0,
        base.min_score,
        0.05,
        help=f"Applies to every category except those with their own: {own_thresholds}."
        if own_thresholds
        else None,
    )
    min_frames = st.sidebar.slider(
        "Minimum frames detected",
        1,
        20,
        DEFAULT_CONFIG.min_frames,
        help="YAMNet scores about two frames per second, and one short sound "
        "usually appears in two or three of them.",
    )
    for name, category in by_name.items():
        if name in selected and category.min_level_db is not None:
            level = st.sidebar.slider(
                f"{name}: minimum loudness (dBFS)",
                -60,
                0,
                int(category.min_level_db),
                1,
                help="Quieter frames are ignored for this category. 0 is the loudest "
                "a recording can be. The right value depends on your microphone, so "
                "compare a normal and a loud recording to set it.",
            )
            by_name[name] = dataclasses.replace(category, min_level_db=float(level))
    config = dataclasses.replace(
        base,
        categories=tuple(by_name[name] for name in selected),
        min_score=min_score,
        min_frames=min_frames,
    )
    return config, method == TRAINED


def previous_recommendation(recording_id, intervention_id, summary):
    """Remember this recording's recommended intervention for the browser session
    and return the one recommended for the recording before it (FR15).

    Only a recording's id, its intervention id and a small summary derived from
    its results (`visuals.RecordingSummary`, for "Your session") are kept, never
    its audio. Analysing the same recording again after a settings change
    replaces its entry, so a recording is never compared with itself or counted twice.
    """
    history = st.session_state.setdefault("recommendations", [])
    if history and history[-1][0] == recording_id:
        history[-1] = (recording_id, intervention_id, summary)
    else:
        history.append((recording_id, intervention_id, summary))
    return history[-2][1] if len(history) > 1 else None


def show_decision(decision, stronger_than=None, earlier="your last recording"):
    """Show the decision. `stronger_than` is the previous recording's intervention
    when this recording needs a stronger one, which turns the link into a prompt;
    `earlier` names what it is compared with."""
    st.subheader("Recommendation")
    if decision.intervention:
        st.success(f"**{decision.intervention.name}**: {decision.intervention.description}")
        if decision.intervention.actions:  # FR20
            st.markdown(
                "**Things you can do**\n\n"
                + "\n".join(f"- {action}" for action in decision.intervention.actions)
            )
        if stronger_than:
            before = config.intervention(stronger_than).name
            st.info(
                f"**More disruptive than {earlier}.** That one called for "
                f"{before.lower()}; this one calls for {decision.intervention.name.lower()}. "
                "Switch playlist?"
            )
        playlist = PLAYLISTS.get(decision.intervention.id)
        if playlist:
            verb = "Switch to" if stronger_than else "Open"
            st.link_button(
                f"{verb} {playlist.name} in Spotify", playlist.url, icon="🎧", width="stretch"
            )
            st.caption(
                "A suggested playlist. On a phone it opens the Spotify app if you have "
                "it; otherwise Spotify's web player. This app sends nothing to Spotify, "
                "and you choose whether to play it."
            )
    else:
        st.info("No intervention recommended.")
    st.write(decision.explanation)
    for warning in decision.warnings:
        st.warning(warning)
    if decision.evidence:
        st.table(
            [
                {
                    "Category": item.category,
                    "Frames detected": f"{item.frames_detected} of {item.total_frames}",
                    "Peak score": f"{item.peak_score:.3f}",
                    "Peak label": item.peak_label or "-",
                    "Met the rule": "Yes" if item.triggered else "No",
                }
                for item in decision.evidence
            ]
        )


st.set_page_config(page_title="Earitation", page_icon="👂", layout="centered")
st.title("👂 Earitation")
st.write(
    "Spot the sounds that irritate your ears in a recording, and get a suggestion "
    "for tuning them out."
)
st.caption(
    "Proof of concept. Suggestions are not medical advice, and a detected sound "
    "does not show that anyone is distracted or distressed. Sounds are only "
    "assessed within the clip."
)
st.info(
    "**How your audio is handled.** Your recording or file is sent to the server "
    "running this app, which is a third-party cloud service if you opened a hosted "
    "link. It is analysed there and is not saved by this app or sent to any other "
    f"service. When listening live, each {LIVE_SECONDS} seconds of audio is sent "
    "and handled the same way while the app keeps listening. Until you close or "
    "reload the page, the app remembers each recording's recommendation, the "
    "sounds that met the rule and its median loudness, never its audio, so it can "
    "tell you when things get more disruptive and summarise your session."
)

config, use_detector = build_config()
if not st.checkbox(
    "I understand how my audio is handled, and I will not record or upload other "
    "people without their consent."
):
    st.stop()

source = st.radio("Audio source", [UPLOAD, RECORD, LIVE], horizontal=True)
earlier = "your last recording"
if source == LIVE:
    st.caption(
        f"Press Start listening. Every {LIVE_SECONDS} seconds the app analyses what "
        "it heard and updates the recommendation, while it keeps listening. Avoid "
        "capturing other people without their consent."
    )
    auto_open = st.toggle(
        "Open Spotify automatically for the first recommendation",
        value=True,
        help="When the first recommendation comes up, its Spotify playlist appears "
        "in a player on this page, so you stay in the app. On a computer, the app "
        "also tries to open it in the Spotify app, if you have it; your browser may "
        "ask first. Later changes only prompt you.",
    )
    target = st.session_state.get("auto_open_target") or {}
    playing = PLAYLISTS.get(target.get("intervention"))
    piece = live_component.listen(
        key="live",
        open_for=target.get("session") if auto_open else None,
        app_url=playing.app_url if auto_open and playing else None,
    )
    # The player stays in this fixed place so that later results, which rerun
    # the page every period, do not reload it and stop the music.
    if auto_open and playing:
        components.iframe(playing.embed_url, height=152)
        st.caption(
            f"Spotify player: {playing.name}. Press play. You hear full tracks if you "
            "are signed in to Spotify in this browser, otherwise 30-second previews."
        )
    # Load YAMNet before the first period arrives: a new period interrupts a
    # run that is still loading the model, so period 1 would otherwise be lost
    # on a fresh server. Errors are reported when analysis runs below.
    try:
        get_classifier()
    except Exception:
        pass
    if piece is None:
        st.stop()
    try:
        recording_id, number, audio_bytes = parse_piece(piece)
    except LivePieceError as error:
        st.error(str(error))
        st.stop()
    st.caption(f"Showing the latest {LIVE_SECONDS} seconds (period {number}).")
    earlier = f"the previous {LIVE_SECONDS} seconds"
else:
    if source == UPLOAD:
        uploaded = st.file_uploader(
            "Choose an audio file", type=["wav", "flac", "ogg", "mp3"]
        )
    else:
        st.caption(
            "Record about 10 seconds; a sound has to recur for several seconds to meet "
            "the default rule. Avoid capturing other people without their consent."
        )
        uploaded = st.audio_input("Record a clip")
    if uploaded is None:
        st.stop()
    recording_id, audio_bytes = uploaded.file_id, uploaded.getvalue()
    st.audio(audio_bytes)

try:
    waveform = load_audio(io.BytesIO(audio_bytes))
except AudioLoadError as error:
    st.error(str(error))
    st.stop()

try:
    classifier = get_classifier()
except Exception as error:
    st.error(
        "YAMNet could not be loaded. It needs an internet connection the first "
        f"time it runs. Details: {error}"
    )
    st.stop()

with st.spinner("Analysing audio..."):
    yamnet, embeddings = classifier.analyse(waveform)
    yamnet = dataclasses.replace(
        yamnet, levels_db=frame_levels_db(waveform, yamnet.num_frames)
    )
    predictions = yamnet
    if use_detector:
        try:
            predictions = add_detector_scores(yamnet, get_detector(), embeddings)
        except Exception as error:
            st.error(f"The trained detector could not be loaded. Details: {error}")
            st.stop()

decision = decide(predictions, config)
current = decision.intervention.id if decision.intervention else None
previous = previous_recommendation(
    recording_id, current, visuals.summarise_recording(decision, predictions)
)
show_decision(
    decision, previous if previous and is_stronger(current, previous) else None, earlier
)
if use_detector:
    st.caption(
        "Clicking, typing, banging and alarms were judged by the trained detector: "
        "a frame counts when its probability is 0.5 or more. It is experimental: it "
        "has been tried on only a few real recordings, and never on music."
    )

st.subheader("Top sounds detected")
st.table(
    [
        {"Sound": item.label, "Mean score": f"{item.score:.3f}"}
        for item in yamnet.top_k(5)
    ]
)
st.caption("YAMNet's scores are model confidence values, not probabilities.")

dark = getattr(st.context.theme, "type", None) == "dark"
with st.expander("Sound over time", expanded=False):
    scores = visuals.category_scores(predictions, config)
    if scores.empty:
        st.caption("No sound categories are selected, so there are no scores to show.")
    else:
        st.altair_chart(
            visuals.score_chart(scores, dark),
            alt="Line chart of each selected sound's score in every frame of the clip.",
        )
        st.caption(
            "Each line is a sound's score in each frame (one every 0.48 seconds). A dot "
            "marks a frame that counted towards the rule: at or above the dashed "
            "threshold and, for loud speech, loud enough. A sound meets the rule when "
            f"at least {config.min_frames} frames count."
        )
    levels = visuals.frame_levels(predictions)
    if not levels.empty:
        st.altair_chart(
            visuals.loudness_chart(levels, visuals.loudness_minimums(config), dark),
            alt="Line chart of the loudness of every frame, in dBFS.",
        )
        st.caption("Loudness of each frame in dBFS; 0 is the loudest a recording can be.")

with st.expander("Your session", expanded=False):
    summaries = [entry[2] for entry in st.session_state["recommendations"]]
    st.metric("Recordings and live periods analysed", len(summaries))
    st.markdown("**Recommendation strength, in order**")
    st.altair_chart(
        visuals.strength_chart(visuals.session_history(summaries, config), config, dark),
        alt="Chart of the strength of each recommendation this session, in order.",
    )
    st.table(visuals.recommendation_counts(summaries, config), hide_index=True)
    sounds = visuals.category_counts(summaries)
    if sounds.empty:
        st.caption("No sound has met the rule yet this session.")
    else:
        st.table(sounds, hide_index=True)
    st.caption(
        "Worked out from this page's results only: each recording's recommendation, "
        "the sounds that met the rule and its median loudness. Nothing here is saved "
        "or sent anywhere, and it is cleared when you close or reload the page."
    )

# FR17: the first recommendation of a live listening session puts its playlist
# in the player above, and (on a computer) the listener tries the Spotify app.
# No tab is opened. Later recommendations only prompt (FR15).
if source == LIVE and auto_open and decision.intervention:
    if decision.intervention.id in PLAYLISTS and target.get("session") != piece["session"]:
        st.session_state["auto_open_target"] = {
            "session": piece["session"], "intervention": decision.intervention.id
        }
        st.rerun()
