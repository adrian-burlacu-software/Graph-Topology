"""The depot's vans, read from data/vans.csv."""
from __future__ import annotations

import csv
from dataclasses import dataclass
from pathlib import Path

DATA = Path(__file__).resolve().parents[1] / "data"


@dataclass
class Van:
    plate: str
    name: str
    depot: str
    load: int
    range: int


def read_vans(path: Path = DATA / "vans.csv") -> list:
    """Every van, in the file's order."""
    with open(path, encoding="utf-8") as stream:
        return [Van(row["plate"], row["name"], row["depot"],
                    int(row["load"]), int(row["range"]))
                for row in csv.DictReader(stream)]


def at_depot(vans: list, depot: str) -> list:
    """The vans kept at one depot."""
    return [van for van in vans if van.depot == depot]


def total_load(vans: list) -> int:
    """How many kilos all the vans carry together."""
    return sum(van.load for van in vans)


def weakest(vans: list):
    """The van with the shortest range, or None for no vans."""
    return min(vans, key=lambda van: van.range) if vans else None


def clean_plate(plate: str) -> str:
    """A number plate in capitals, its spaces taken out."""
    return plate.replace(" ", "").upper()
