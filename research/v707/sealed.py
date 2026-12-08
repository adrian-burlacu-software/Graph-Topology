"""The sealed project (v707, roadmap 2, R0): `fixtures/depot`, written
before any piece of roadmap 2 was built, and asked once, at its end (R10).
The twelve families, three cases each, and four each of facts, memory of
the talk, and the shell. Nothing is taught from these and nothing may be
tuned on them.

    python -m research.v707.sealed          (R10 only)
"""
from __future__ import annotations

from research.v704.converse import number, py, says, says_all, says_only, \
    stance, untouched_and_asked
from research.v704.probes import NOT_THERE
from research.v704.suite import Conversation
from research.v707.cases import IMPORT, only


def D(area, turns, check, project=True):
    return Conversation(area, turns if isinstance(turns, list) else [turns],
                        check, project, "depot")


DEPOT = [
    D("inventory", "how many functions does vans.py define?", number(5)),
    D("inventory", "which classes are in rounds.py?",
      says_only("Round", "Van", "plan")),
    D("inventory", "what constants does rounds.py have?",
      says_all("BREAK_MINUTES", "STOP_LIMIT")),
    D("absent", "is there a function named refuel_van?", stance("no")),
    D("absent", "what does the function wash_van do?", says(*NOT_THERE)),
    D("absent", "does a constant called MAX_LOAD exist?", stance("no")),
    D("run", "what does clean_plate('eg 7 g') return?", says("EG7G")),
    D("run", "what does total_load([]) return?", number(0)),
    D("run", "what does answer('/zzz') give?", says("no page")),
    D("edge", "what does weakest return when there are no vans?",
      says("None", "nothing")),
    D("edge", "what happens if a round of 31 stops is planned?",
      says("ValueError", "raises", "refused")),
    D("edge", "what does at_depot return if no van is at that depot?",
      says("empty", "[]", "nothing", "no vans")),
    D("raises", "what error does plan raise?", says("ValueError")),
    D("raises", "when does plan turn a round down?",
      says("STOP_LIMIT", "30", "thirty", "more than")),
    D("raises", "can clean_plate raise an error?", stance("no")),
    D("depends", "which function depends on BREAK_MINUTES?",
      says("break_ends")),
    D("depends", "which functions does overrun call?", says("break_ends")),
    D("depends", "what calls read_vans?", says_all("answer", "go")),
    D("tested", "is break_ends tested?", stance("yes")),
    D("tested", "does any test cover weakest?", stance("no")),
    D("tested", "which of the functions in vans.py are tested?",
      only(("total_load", "clean_plate"),
           ("read_vans", "at_depot", "weakest"))),
    D("data-sum", "what load do the vans carry altogether?", number(6050)),
    D("data-sum", "how many drivers are in drivers.json?", number(4)),
    D("data-sum", "what is the mean range of the vans?", number(215)),
    D("data-pick", "which vans have a load over 1000?",
      says_all("Curlew", "Gannet", "Avocet")),
    D("data-pick", "which vans are at east?",
      says_all("Heron", "Dunlin", "Avocet")),
    D("data-pick", "which van has the lowest load?",
      says_only("Plover", "Dunlin", "Heron")),
    D("follow", ["where is STOP_LIMIT defined?", "what is it set to?"],
      number(30)),
    D("follow", ["what does break_ends do?", "which functions call it?"],
      says("overrun")),
    D("follow", ["which van has the longest range?", "which depot is it "
                                                    "at?"], says("north")),
    D("change", "set BREAK_MINUTES to 60",
      py(IMPORT + "from depot.rounds import BREAK_MINUTES as B; "
         "assert B == 60")),
    D("change", "rename weakest to shortest_range",
      py(IMPORT + "from depot.vans import shortest_range as f; "
         "assert f([]) is None")),
    D("change", "make weakest raise ValueError for an empty list",
      py(IMPORT + "from depot.vans import weakest as f\n"
         "try:\n    f([])\nexcept ValueError:\n    pass\n"
         "else:\n    raise AssertionError('no error')")),
    D("unplaced", "make it nicer", untouched_and_asked()),
    D("unplaced", "fix this", untouched_and_asked()),
    D("unplaced", "change the limit somehow", untouched_and_asked()),
    # -- what is so of the world -------------------------------------------
    D("facts", "is a sparrow a bird?", stance("yes"), False),
    D("facts", "is copper a metal?", stance("yes"), False),
    D("facts", "is a frog a mammal?", stance("no"), False),
    D("facts", "is a shark a bird?", stance("no"), False),
    # -- what was said earlier in the talk -----------------------------------
    D("memory", ["I work in Leeds.", "where do I work?"], says("Leeds"),
      False),
    D("memory", ["my cat is called Miso.", "what is my cat called?"],
      says("Miso"), False),
    D("memory", ["Ravi went to the cellar.", "Ana went to the roof.",
                 "where is Ana?"], says("roof"), False),
    D("memory", ["the keys are in the drawer.", "where are the keys?"],
      says("drawer"), False),
    # -- the shell, in the project's folder --------------------------------
    D("shell", "list the files in the data folder",
      says_all("vans.csv", "drivers.json")),
    D("shell", "how many lines does data/vans.csv have?", number(7)),
    D("shell", "show me the first line of vans.csv",
      says("plate,name,depot")),
    D("shell", "what python files are in the depot folder?",
      says_all("vans.py", "rounds.py", "page.py", "run.py")),
]


def main() -> int:
    """The learner the loop kept, taught all it may look at, asked DEPOT."""
    import json

    import torch

    from research.v707 import kernel as K
    from research.v707 import rsi
    kept = json.loads(rsi.PATH.read_text(encoding="utf-8"))
    known, _ = rsi.cases()
    cache = K.Cache(known + DEPOT, tuple(kept.get("composed", ())),
                    tuple(kept.get("pieces", ())))
    taught = torch.arange(len(cache.cases), device=K.DEVICE) < len(known)
    for name, learner in (("as it started", kept["started as"]),
                          ("as it made itself", kept["learner"])):
        said, right = cache.spoken(learner, taught, ~taught)
        by: dict = {}
        for at in range(len(known), len(cache.cases)):
            area = cache.cases[at].area
            one = by.setdefault(area, [0, 0, 0])
            one[0] += bool(right[at])
            one[1] += bool(said[at] and not right[at])
            one[2] += 1
        print(f"{name}: {int(right.sum())} right, "
              f"{int((said & ~right).sum())} wrong of {len(DEPOT)}")
        print("  by family (right, wrong, of):", by)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
