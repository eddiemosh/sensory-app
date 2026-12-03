"""Default rules, and the Spotify playlist and actions suggested for each intervention.

Labels are real YAMNet class names.

The score threshold and frame count are provisional starting points: they have
not been tuned or measured, and should be set from the ESC-50 evaluation.
"""

from dataclasses import dataclass

from earitation.decision import EngineConfig, Intervention, SoundCategory

SPOTIFY_PLAYLIST_PREFIX = "https://open.spotify.com/playlist/"


@dataclass(frozen=True)
class Playlist:
    """A Spotify playlist suggested for an intervention (FR14, decision D5 route 1).

    The app sends nothing to Spotify itself and starts no playback, so it works
    for any user, with or without Spotify Premium. The same playlist is offered
    as a web link, a Spotify-app link and an in-page player (FR17).
    """

    name: str
    url: str

    def __post_init__(self):
        playlist_id = self.url.removeprefix(SPOTIFY_PLAYLIST_PREFIX)
        if (
            not self.url.startswith(SPOTIFY_PLAYLIST_PREFIX)
            or not playlist_id.isascii()
            or not playlist_id.isalnum()
        ):
            raise ValueError(f"{self.name}: not a Spotify playlist link: {self.url!r}")

    @property
    def playlist_id(self) -> str:
        return self.url.removeprefix(SPOTIFY_PLAYLIST_PREFIX)

    @property
    def app_url(self) -> str:
        """Opens the playlist in the Spotify app, where one is installed."""
        return f"spotify:playlist:{self.playlist_id}"

    @property
    def embed_url(self) -> str:
        """Spotify's player for the playlist, shown inside the app's page."""
        return f"https://open.spotify.com/embed/playlist/{self.playlist_id}"

# Each intervention also suggests a few simple actions (FR20, decision D10).
# They are everyday suggestions, not medical advice (NFR4), and a judgement
# rather than a measurement. Alarms lead to stronger masking, or to general
# focus with other sounds, so both start with a check that the alarm is not a
# warning before the user blocks it out.
GENTLE_INSTRUMENTAL = Intervention(
    "gentle_instrumental",
    "Gentle instrumental audio",
    "Soft, low-tempo instrumental music to sit over small repetitive sounds.",
    actions=(
        "Play the music through headphones, so it covers the sound better.",
        "If the sound keeps bothering you, take a short break away from it.",
    ),
)
STRONGER_MASKING = Intervention(
    "stronger_masking",
    "Stronger masking audio",
    "Steady broadband sound, such as brown noise, to mask sudden loud sounds.",
    actions=(
        "If it is an alarm, check it is not a warning before you block it out.",
        "Use noise-cancelling headphones or earplugs if you have them.",
        "If you can, move somewhere quieter for a while.",
    ),
)
GENERAL_FOCUS = Intervention(
    "general_focus",
    "General focus audio",
    "A general focus playlist for environments with several distracting sounds.",
    actions=(
        "If one of the sounds is an alarm, check it is not a warning before you "
        "block it out.",
        "If you can, move somewhere quieter, such as another room.",
        "Take a short break, then come back to what you were doing.",
    ),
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

# Interventions from weakest to strongest (FR15, decision D6). A recording that
# needs a stronger intervention than the recording before it gets a prompt to
# switch playlist. General focus is strongest because it means several
# distracting sounds at once. The order is a judgement, not a measurement.
ESCALATION_ORDER = (GENTLE_INSTRUMENTAL.id, STRONGER_MASKING.id, GENERAL_FOCUS.id)


def is_stronger(intervention_id: str | None, than_id: str | None) -> bool:
    """Whether one intervention is stronger than another; None means no intervention."""

    def strength(i):
        return 0 if i is None else ESCALATION_ORDER.index(i) + 1

    return strength(intervention_id) > strength(than_id)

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
