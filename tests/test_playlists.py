"""Spotify playlist links for each intervention (FR14)."""

import pytest

from sensoryaware.config import DEFAULT_CONFIG, PLAYLISTS, SPOTIFY_PLAYLIST_PREFIX, Playlist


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
