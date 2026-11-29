"""Checking each piece of live audio the browser sends (FR16)."""

import base64

import pytest

from sensoryaware.live import MAX_PIECE_BYTES, LivePieceError, parse_piece


def test_piece_gives_id_number_and_wav_bytes():
    wav = b"RIFF....WAVEfmt "
    recording_id, number, data = parse_piece(
        {"session": "ab12", "seq": 3, "seconds": 10, "wav": base64.b64encode(wav).decode()}
    )
    assert recording_id == "live-ab12-3"
    assert number == 3
    assert data == wav


@pytest.mark.parametrize(
    "value",
    [
        None,
        "not a dict",
        {"session": "ab12", "seq": 1},
        {"session": "ab12", "seq": "1", "wav": "UklGRg=="},
        {"session": "ab12", "seq": 1, "wav": "not base64!"},
    ],
)
def test_malformed_pieces_are_rejected(value):
    with pytest.raises(LivePieceError):
        parse_piece(value)


def test_oversized_piece_is_rejected():
    too_big = "A" * (MAX_PIECE_BYTES * 4 // 3 + 8)
    with pytest.raises(LivePieceError):
        parse_piece({"session": "ab12", "seq": 1, "wav": too_big})
