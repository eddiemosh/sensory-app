"""Default rules, and the Spotify playlist suggested for each intervention.

Labels are real YAMNet class names.

The score threshold and frame count are provisional starting points: they have
not been tuned or measured, and should be set from the ESC-50 evaluation.
"""

from dataclasses import dataclass

from sensoryaware.decision import EngineConfig, Intervention, SoundCategory

SPOTIFY_PLAYLIST_PREFIX = "https://open.spotify.com/playlist/"


@dataclass(frozen=True)
class Playlist:
    """A Spotify playlist suggested for an intervention (FR14, decision D5 route 1).

    The app only shows a link: it sends nothing to Spotify and starts no
    playback, so it works for any user, with or without Spotify Premium.
    """

    name: str
    url: str

    def __post_init__(self):
        if not self.url.startswith(SPOTIFY_PLAYLIST_PREFIX):
            raise ValueError(f"{self.name}: not a Spotify playlist link: {self.url!r}")

GENTLE_INSTRUMENTAL = Intervention(
    "gentle_instrumental",
    "Gentle instrumental audio",
    "Soft, low-tempo instrumental music to sit over small repetitive sounds.",
)
STRONGER_MASKING = Intervention(
    "stronger_masking",
    "Stronger masking audio",
    "Steady broadband sound, such as brown noise, to mask sudden loud sounds.",
)
GENERAL_FOCUS = Intervention(
    "general_focus",
    "General focus audio",
    "A general focus playlist for environments with several distracting sounds.",
)

# Spotify's own playlists, chosen to match each intervention's description;
# swap in your own. Each link was checked on 2026-11-29.
PLAYLISTS = {
    GENTLE_INSTRUMENTAL.id: Playlist(
        "Peaceful Piano", SPOTIFY_PLAYLIST_PREFIX + "37i9dQZF1DX4sWSpwq3LiO"
    ),
    STRONGER_MASKING.id: Playlist("Brown Noise", SPOTIFY_PLAYLIST_PREFIX + "37i9dQZF1DX4hpot8sYudB"),
    GENERAL_FOCUS.id: Playlist("Deep Focus", SPOTIFY_PLAYLIST_PREFIX + "37i9dQZF1DWZeKCadgRdKQ"),
}

DEFAULT_CONFIG = EngineConfig(
    categories=(
        SoundCategory(
            "clicking",
            "Clicking and ticking",
            ("Clicking", "Tick", "Tick-tock", "Clickety-clack"),
            GENTLE_INSTRUMENTAL.id,
        ),
        SoundCategory(
            "typing",
            "Typing",
            ("Typing", "Computer keyboard", "Typewriter"),
            GENTLE_INSTRUMENTAL.id,
        ),
        SoundCategory(
            "chewing",
            "Chewing",
            ("Chewing, mastication",),
            GENTLE_INSTRUMENTAL.id,
        ),
        SoundCategory(
            "banging",
            "Banging and knocking",
            ("Bang", "Thump, thud", "Knock", "Slam", "Hammer"),
            STRONGER_MASKING.id,
        ),
        SoundCategory(
            "alarms",
            "Alarms and beeps",
            ("Alarm", "Alarm clock", "Beep, bleep", "Buzzer", "Ringtone"),
            STRONGER_MASKING.id,
        ),
        # Speech is everywhere and hard to mask, so only confident, loud speech
        # counts (decision D4). Both thresholds are provisional, and the
        # loudness one depends on the microphone's gain.
        SoundCategory(
            "speech",
            "Loud speech",
            (
                "Speech",
                "Child speech, kid speaking",
                "Conversation",
                "Shout",
                "Yell",
                "Children shouting",
                "Hubbub, speech noise, speech babble",
            ),
            STRONGER_MASKING.id,
            min_score=0.6,
            min_level_db=-20.0,
        ),
    ),
    interventions=(GENTLE_INSTRUMENTAL, STRONGER_MASKING, GENERAL_FOCUS),
    multi_category_intervention=GENERAL_FOCUS.id,
    min_score=0.2,
    min_frames=4,
)
