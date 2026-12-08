"""What the depot's page answers to a path."""
from __future__ import annotations

from depot.vans import read_vans

BUILD = "2.0.3"


def answer(path: str) -> str:
    """The text for a path of the page."""
    if path == "/vans":
        return ", ".join(van.name for van in read_vans())
    if path == "/ping":
        return f"pong {BUILD}"
    return "no page"
