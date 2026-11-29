"""SensoryAware demonstration. Run with: streamlit run app.py"""

import dataclasses
import io
import sys
from pathlib import Path

import streamlit as st

sys.path.insert(0, str(Path(__file__).resolve().parent / "src"))

from sensoryaware import live_component  # noqa: E402
from sensoryaware.audio import AudioLoadError, frame_levels_db, load_audio  # noqa: E402
from sensoryaware.config import DEFAULT_CONFIG, PLAYLISTS, is_stronger  # noqa: E402
from sensoryaware.decision import decide  # noqa: E402
from sensoryaware.detector import (  # noqa: E402
    FrameDetector,
    add_detector_scores,
    use_trained_detector,
)
from sensoryaware.live import LIVE_SECONDS, LivePieceError, parse_piece  # noqa: E402
from sensoryaware.model import YamnetClassifier  # noqa: E402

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


def previous_recommendation(recording_id, intervention_id):
    """Remember this recording's recommended intervention for the browser session
    and return the one recommended for the recording before it (FR15).

    Only a recording's id and its intervention id are kept, never its audio.
    Analysing the same recording again after a settings change replaces its
    entry, so a recording is never compared with itself.
    """
    history = st.session_state.setdefault("recommendations", [])
    if history and history[-1][0] == recording_id:
        history[-1] = (recording_id, intervention_id)
    else:
        history.append((recording_id, intervention_id))
    return history[-2][1] if len(history) > 1 else None


def show_decision(decision, stronger_than=None, earlier="your last recording"):
    """Show the decision. `stronger_than` is the previous recording's intervention
    when this recording needs a stronger one, which turns the link into a prompt;
    `earlier` names what it is compared with."""
    st.subheader("Recommendation")
    if decision.intervention:
        st.success(f"**{decision.intervention.name}**: {decision.intervention.description}")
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
            st.link_button(f"{verb} {playlist.name} in Spotify", playlist.url, icon="🎧")
            st.caption(
                "A suggested playlist. It opens in Spotify in a new tab; this app sends "
                "nothing to Spotify, and you choose whether to play it."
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
    "reload the page, the app remembers each recording's recommendation, not its "
    "audio, so it can tell you when things get more disruptive."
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
        help="When you press Start listening, a new tab opens and waits. As soon as "
        "a recommendation comes up, the tab goes to its Spotify playlist; you still "
        "press play. Later changes only prompt you. Browsers only allow new tabs "
        "straight after a click, which is why the tab opens at the start.",
    )
    target = st.session_state.get("auto_open_target") or {}
    piece = live_component.listen(
        key="live",
        auto_open=auto_open,
        open_for=target.get("session"),
        open_url=target.get("url"),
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
    if target.get("session") == piece["session"]:
        st.caption(f"Opened {target['name']} in Spotify for this session's first recommendation.")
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

st.subheader("Top sounds detected")
st.table(
    [
        {"Sound": item.label, "Mean score": f"{item.score:.3f}"}
        for item in yamnet.top_k(5)
    ]
)
st.caption("YAMNet's scores are model confidence values, not probabilities.")

decision = decide(predictions, config)
current = decision.intervention.id if decision.intervention else None
previous = previous_recommendation(recording_id, current)
show_decision(
    decision, previous if previous and is_stronger(current, previous) else None, earlier
)
if use_detector:
    st.caption(
        "Clicking, typing, banging and alarms were judged by the trained detector: "
        "a frame counts when its probability is 0.5 or more. It is experimental: it "
        "has been tried on only a few real recordings, and never on music."
    )

# FR17: the first recommendation of a live listening session opens its playlist
# in the tab the browser opened when listening started. The rerun passes the
# playlist to the listener; later recommendations only prompt (FR15).
if source == LIVE and auto_open and decision.intervention:
    playlist = PLAYLISTS.get(decision.intervention.id)
    if playlist and target.get("session") != piece["session"]:
        st.session_state["auto_open_target"] = {
            "session": piece["session"], "url": playlist.url, "name": playlist.name
        }
        st.rerun()
