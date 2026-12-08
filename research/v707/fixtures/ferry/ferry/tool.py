"""The line's command: boats, seats."""
from __future__ import annotations

import sys

from ferry.boats import read_boats, total_seats


def start(argv: list | None = None) -> int:
    """Run one command of the line's tool."""
    argv = sys.argv[1:] if argv is None else argv
    boats = read_boats()
    if argv[:1] == ["seats"]:
        print(total_seats(boats))
    else:
        for boat in boats:
            print(boat.name)
    return 0
