"""The line's boats, read from data/boats.csv."""
from __future__ import annotations

import csv
from dataclasses import dataclass
from pathlib import Path

DATA = Path(__file__).resolve().parents[1] / "data"


@dataclass
class Boat:
    code: str
    name: str
    route: str
    seats: int
    speed: int


def read_boats(path: Path = DATA / "boats.csv") -> list:
    """Every boat of the line, in the file's order."""
    with open(path, encoding="utf-8") as stream:
        return [Boat(row["code"], row["name"], row["route"],
                     int(row["seats"]), int(row["speed"]))
                for row in csv.DictReader(stream)]


def on_route(boats: list, route: str) -> list:
    """The boats that sail one route."""
    return [boat for boat in boats if boat.route == route]


def total_seats(boats: list) -> int:
    """How many passengers all the boats carry together."""
    return sum(boat.seats for boat in boats)


def slowest(boats: list):
    """The boat with the lowest speed, or None for no boats."""
    return min(boats, key=lambda boat: boat.speed) if boats else None


def short_code(code: str) -> str:
    """A boat code in small letters, its dashes and spaces taken out."""
    return code.replace("-", "").replace(" ", "").lower()
