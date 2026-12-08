"""The depot's command: vans, load."""
from __future__ import annotations

import sys

from depot.vans import read_vans, total_load


def go(argv: list | None = None) -> int:
    """Run one command of the depot's tool."""
    argv = sys.argv[1:] if argv is None else argv
    vans = read_vans()
    if argv[:1] == ["load"]:
        print(total_load(vans))
    else:
        for van in vans:
            print(van.name)
    return 0
