"""Spotify playlist links for each intervention (FR14) and which intervention is
stronger, for the prompt to switch playlist (FR15)."""

import pytest

from sensoryaware.config import (
    DEFAULT_CONFIG,
    ESCALATION_ORDER,
    PLAYLISTS,
    SPOTIFY_PLAYLIST_PREFIX,
    Playlist,
    is_stronger,
)


def test_every_intervention_has_a_spotify_playlist():
    assert set(PLAYLISTS) == {intervention.id for intervention in DEFAULT_CONFIG.interventions}
    for playlist in PLAYLISTS.values():
        assert playlist.name
        assert playlist.url.startswith(SPOTIFY_PLAYLIST_PREFIX)


@pytest.mark.parametrize(
    "url",
    [
        "",
        "http://open.spotify.com/playlist/37i9dQZF1DX4sWSpwq3LiO",
        "https://open.spotify.com.example.com/playlist/x",
        "https://example.com/?u=https://open.spotify.com/playlist/x",
        "javascript:alert(1)",
    ],
)
def test_a_link_that_is_not_a_spotify_playlist_is_rejected(url):
    with pytest.raises(ValueError):
        Playlist("Bad", url)


def test_escalation_order_ranks_every_intervention_once():
    assert sorted(ESCALATION_ORDER) == sorted(i.id for i in DEFAULT_CONFIG.interventions)


@pytest.mark.parametrize(
    "intervention, than, expected",
    [
        ("stronger_masking", "gentle_instrumental", True),
        ("general_focus", "stronger_masking", True),
        ("gentle_instrumental", None, True),
        ("gentle_instrumental", "stronger_masking", False),
        ("stronger_masking", "stronger_masking", False),
        (None, "gentle_instrumental", False),
        (None, None, False),
    ],
)
def test_is_stronger_follows_the_escalation_order(intervention, than, expected):
    assert is_stronger(intervention, than) is expected


def test_each_playlist_has_app_and_player_links():
    playlist = PLAYLISTS["stronger_masking"]
    playlist_id = playlist.url.rsplit("/", 1)[1]
    assert playlist.app_url == f"spotify:playlist:{playlist_id}"
    assert playlist.embed_url == f"https://open.spotify.com/embed/playlist/{playlist_id}"


@pytest.mark.parametrize("suffix", ["abc/def", "abc?x=1", 'abc"onload=1', "", "ab c"])
def test_a_playlist_id_must_be_letters_and_digits_only(suffix):
    with pytest.raises(ValueError):
        Playlist("Bad", SPOTIFY_PLAYLIST_PREFIX + suffix)
