"""The live listener as a Streamlit component (FR16, decision D7).

Its front end is `live_listener/index.html`. Tests replace `listen` with a
stand-in, as they replace YAMNet, because Streamlit's test harness cannot run
browser code.
"""

from pathlib import Path

import streamlit.components.v1 as components

from sensoryaware.live import LIVE_SECONDS

_listener = components.declare_component(
    "live_listener", path=str(Path(__file__).resolve().parent / "live_listener")
)


def listen(key: str, open_for: str | None = None, app_url: str | None = None):
    """Show Start/Stop listening; return the latest piece the browser sent, or None.

    Once `app_url` (a `spotify:` link) is set for listening session `open_for`,
    the browser tries once to open it in the Spotify app, on a computer only
    (FR17). No tab is opened.
    """
    return _listener(seconds=LIVE_SECONDS, open_for=open_for, app_url=app_url,
                     key=key, default=None)
