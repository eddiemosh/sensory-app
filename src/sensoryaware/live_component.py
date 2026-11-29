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


def listen(key: str):
    """Show Start/Stop listening; return the latest piece the browser sent, or None."""
    return _listener(seconds=LIVE_SECONDS, key=key, default=None)
