"""The rounds drivers go on, and the break each is owed."""
from __future__ import annotations

from dataclasses import dataclass, field
from datetime import datetime, timedelta

#: minutes of break in a round
BREAK_MINUTES = 45
#: the most stops one round may have
STOP_LIMIT = 30


@dataclass
class Round:
    driver: str
    stops: list = field(default_factory=list)
    began: datetime | None = None

    def length(self) -> int:
        """How many stops the round has."""
        return len(self.stops)


def break_ends(began: datetime) -> datetime:
    """When a break begun at `began` is over."""
    return began + timedelta(minutes=BREAK_MINUTES)


def plan(driver: str, stops: list, rounds: list, began: datetime) -> Round:
    """A new round, refused when it has more than STOP_LIMIT stops."""
    if len(stops) > STOP_LIMIT:
        raise ValueError(f"a round has at most {STOP_LIMIT} stops")
    made = Round(driver, list(stops), began)
    rounds.append(made)
    return made


def overrun(rounds: list, now: datetime) -> list:
    """The rounds whose break should be over."""
    return [one for one in rounds if break_ends(one.began) < now]
