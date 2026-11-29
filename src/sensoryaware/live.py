"""Live listening (FR16, decision D7): check each piece of audio the browser sends.

The live listener records in the browser and, every LIVE_SECONDS seconds, sends
what it heard as a base64-encoded WAV. Each piece is analysed like a short
recording and then discarded. This module has no Streamlit or TensorFlow code,
so it is unit tested on its own.
"""

import base64
import binascii

LIVE_SECONDS = 10
MAX_PIECE_BYTES = 8 * 1024 * 1024  # 10 s of 16-bit mono at 48 kHz is under 1 MB


class LivePieceError(ValueError):
    """The browser sent something that is not a piece of live audio."""


def parse_piece(value) -> tuple[str, int, bytes]:
    """Return (recording id, piece number, WAV bytes) for one piece of live audio.

    The id combines the listening session and the piece number, so each piece
    counts as a new recording for the comparison with the one before (FR15),
    while a settings change that re-analyses the same piece does not.
    """
    if not isinstance(value, dict):
        raise LivePieceError("Live audio arrived in an unexpected form.")
    session, seq, data = value.get("session"), value.get("seq"), value.get("wav")
    if not (isinstance(session, str) and isinstance(seq, int) and isinstance(data, str)):
        raise LivePieceError("Live audio arrived in an unexpected form.")
    if len(data) > MAX_PIECE_BYTES * 4 // 3 + 4:
        raise LivePieceError("A piece of live audio was too large.")
    try:
        wav = base64.b64decode(data, validate=True)
    except (binascii.Error, ValueError) as error:
        raise LivePieceError("A piece of live audio could not be decoded.") from error
    return f"live-{session}-{seq}", seq, wav
