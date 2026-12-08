"""What the line's site answers to a path."""
from __future__ import annotations

from ferry.boats import read_boats

RELEASE = "0.4.1"


def respond(path: str) -> str:
    """The text for a path of the site."""
    if path == "/boats":
        return ", ".join(boat.name for boat in read_boats())
    if path == "/health":
        return f"up {RELEASE}"
    return "unknown path"
