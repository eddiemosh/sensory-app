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


def listen(key: str, auto_open: bool = False, open_for: str | None = None,
           open_url: str | None = None):
    """Show Start/Stop listening; return the latest piece the browser sent, or None.

    With `auto_open`, the browser opens a waiting tab when listening starts, and
    sends it to `open_url` once that is set for listening session `open_for`
    (FR17).
    """
    return _listener(seconds=LIVE_SECONDS, auto_open=auto_open, open_for=open_for,
                     open_url=open_url, key=key, default=None)
