"""A fourth project, asked once (v707, F7): `fixtures/ferry`, written after
the kernel's feelings were built and before it was ever run on it. The
twelve families of `cases`, three cases each, the answers read off the
project and checked by running its code. Nothing is taught from these and
nothing was tuned on them: they are asked once, and the totals reported.

    python -m research.v707.fresh
"""
from __future__ import annotations

from research.v704.converse import number, py, says, says_all, says_only, \
    stance, untouched_and_asked
from research.v704.probes import NOT_THERE
from research.v704.suite import Conversation
from research.v707.cases import IMPORT, only


def F(area, turns, check):
    return Conversation(area, turns if isinstance(turns, list) else [turns],
                        check, True, "ferry")


FERRY = [
    F("inventory", "how many functions are in boats.py?", number(5)),
    F("inventory", "what classes does tickets.py contain?",
      says_only("Booking", "Boat", "expires")),
    F("inventory", "list the constants of tickets.py",
      says_all("FARE_CAP", "HOLD_HOURS")),
    F("absent", "is there a function called refuel?", stance("no")),
    F("absent", "what does the function dock_boat do?", says(*NOT_THERE)),
    F("absent", "is a constant named MAX_SPEED defined?", stance("no")),
    F("run", "what does short_code('F-0 9') return?", says("f09")),
    F("run", "what does total_seats([]) give?", number(0)),
    F("run", "what does respond('/nothing') return?", says("unknown path")),
    F("edge", "what does slowest return for an empty list?",
      says("None", "nothing")),
    F("edge", "what happens when a booking of 9 tickets is made?",
      says("ValueError", "raises", "refused")),
    F("edge", "what does on_route give if no boat sails that route?",
      says("empty", "[]", "nothing", "no boats")),
    F("raises", "which exception does book raise?", says("ValueError")),
    F("raises", "when does book refuse a booking?",
      says("FARE_CAP", "8", "eight", "more than")),
    F("raises", "does short_code raise anything?", stance("no")),
    F("depends", "which function uses HOLD_HOURS?", says("expires")),
    F("depends", "what does lapsed call?", says("expires")),
    F("depends", "who calls read_boats?", says_all("respond", "start")),
    F("tested", "is expires tested?", stance("yes")),
    F("tested", "is slowest covered by any test?", stance("no")),
    F("tested", "which functions in boats.py have tests?",
      only(("total_seats", "short_code"),
           ("read_boats", "on_route", "slowest"))),
    F("data-sum", "how many seats do the boats have in total?", number(810)),
    F("data-sum", "how many crew are listed in crew.json?", number(5)),
    F("data-sum", "what is the average speed of the boats?", number(14.8)),
    F("data-pick", "which boats have more than 200 seats?",
      says_all("Grey Seal", "Storm Petrel")),
    F("data-pick", "who is based in Amble?",
      says_all("Piotr Zielinski", "Mairi Campbell", "Yuki Tanabe")),
    F("data-pick", "which boat has the fewest seats?",
      says_only("Sandpiper", "Marram", "Kittiwake")),
    F("follow", ["where is FARE_CAP defined?", "what is its value?"],
      number(8)),
    F("follow", ["what does expires do?", "what calls it?"], says("lapsed")),
    F("follow", ["which boat is the fastest?", "what route is it on?"],
      says("island")),
    F("change", "set HOLD_HOURS to 48",
      py(IMPORT + "from ferry.tickets import HOLD_HOURS as H; "
         "assert H == 48")),
    F("change", "rename slowest to laggard",
      py(IMPORT + "from ferry.boats import laggard as f; "
         "assert f([]) is None")),
    F("change", "make slowest raise ValueError for an empty list",
      py(IMPORT + "from ferry.boats import slowest as f\n"
         "try:\n    f([])\nexcept ValueError:\n    pass\n"
         "else:\n    raise AssertionError('no error')")),
    F("unplaced", "sort it out", untouched_and_asked()),
    F("unplaced", "improve this", untouched_and_asked()),
    F("unplaced", "change the amount", untouched_and_asked()),
]


def main() -> int:
    """The learner the loop kept, taught all it may look at, asked FERRY."""
    import json

    import torch

    from research.v707 import kernel as K
    from research.v707 import rsi
    kept = json.loads(rsi.PATH.read_text(encoding="utf-8"))
    known, _ = rsi.cases()
    cache = K.Cache(known + FERRY, tuple(kept.get("composed", ())),
                    tuple(kept.get("pieces", ())))
    taught = torch.arange(len(cache.cases), device=K.DEVICE) < len(known)
    for name, learner in (("as it started", kept["started as"]),
                          ("as it made itself", kept["learner"])):
        said, right = cache.spoken(learner, taught, ~taught)
        good = cache.rows["right"] & cache.rows["there"]
        can = torch.zeros_like(taught)
        can[cache.rows["case"][good]] = True
        print(f"{name}: {int(right.sum())} right, "
              f"{int((said & ~right).sum())} wrong of {len(FERRY)}; "
              f"{int((~can & ~taught).sum())} no query of its language "
              "answers")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
