"""Eight small checks of the feelings and of the ways (v706): for bugs, and
for whether the ways could stand where a model stands now. No server, no
model, nothing written; seconds.

    python -m research.v706.checks

1. the order of the ledger is nothing          5. feelings take no question of code
2. the card and one cell agree on every cell   6. the saved round, said again offline
3. is a strong feeling evidence, or a count?   7. do the ways keep silent on what is not theirs?
4. three histories whose end is known          8. a project they were not learnt from

Of HELD (clinic) only counts are printed, never a case: it stays unlooked at.
"""
from __future__ import annotations

import json
import random
from collections import Counter
from unittest import mock

from research.v706 import curriculum, feeling, learn, ways
from research.v706 import queries as Q


def _said(case, found, world_=None):
    """What the ways alone say to a case's last turn: None where they keep
    silent."""
    world_ = world_ or learn.world_of(case)
    chosen = ways.choose(case.turns[-1], world_, found)
    if chosen is None:
        return None
    rows, value = Q.run(chosen[1], world_)
    if Q.empty(chosen[1], value):
        return None
    return Q.said(chosen[1], rows, value)


def _right(case, said) -> bool:
    if getattr(case.check, "changes", False):
        return False                # it asked for a change, and was told
    try:
        return bool(case.check({"reply": {"text": said}}, None))
    except Exception:                               # noqa: BLE001
        return False


def order() -> dict:
    rows = feeling.events()
    straight = feeling.cells(rows)
    chance = random.Random(1)
    same = 0
    for _ in range(20):
        mixed = rows[:]
        chance.shuffle(mixed)
        same += feeling.cells(mixed) == straight
    return {"events": len(rows), "shuffles the same": f"{same} of 20",
            "ok": same == 20}


def every_cell(rings: int = 6) -> dict:
    cells_ = {f"p:{q},{r}": (q, r, -q - r)
              for q in range(-rings, rings + 1)
              for r in range(-rings, rings + 1)
              if max(abs(q), abs(r), abs(q + r)) <= rings}
    grid = feeling.Grid.of(cells_=cells_)
    read = grid.read()
    differ, between = [], 0
    for at, about in enumerate(grid.parts):
        cell = cells_[about]
        if (read["feeling"][at], read["strength"][at], read["valence"][at],
                read["arousal"][at]) != (
                feeling.felt_as(cell), feeling.ring(cell),
                feeling.valence(cell), feeling.arousal(cell)):
            differ.append(cell)
        best = sorted((feeling.towards(cell, name) for name in
                       feeling.FEELINGS), reverse=True)
        between += cell != feeling.MIDDLE and best[0] == best[1]
    return {"cells": len(cells_), "card and one cell differ": differ[:5],
            "cells between two feelings": between,
            "device": grid.device, "ok": not differ}


def inflation() -> dict:
    """How strongly a collection is felt, beside how many ways read it."""
    found = ways.load()
    cells_ = feeling.cells()
    used = Counter()
    for way in found["ways"]:
        for about in feeling.parts_of(way, found["library"])[1:]:
            used[about] += 1
    rows = [{"part": about, "ways using it": used[about],
             "strength": feeling.ring(cells_[about]),
             "valence": feeling.valence(cells_[about])}
            for about in used if about in cells_]
    rows.sort(key=lambda one: -one["strength"])
    by_count = sorted(rows, key=lambda one: -one["ways using it"])
    return {"parts": rows,
            "strongest is the most used":
            bool(rows) and rows[0]["part"] == by_count[0]["part"],
            "ok": not rows or rows[0]["strength"] <=
            3 * min(one["strength"] for one in rows)}


def histories() -> dict:
    """Three made-up histories, each with an end that is known."""
    out = {}
    library = {"k": {"steps": [["is", "kind", "?"], ["is", "file", "?"]]}}
    good = {"from": "symbols", "steps": [["use", "k"]],
            "give": ["list", "name"], "learnt from": "list the a in b"}
    thief = {"from": "uses", "steps": [["is", "name", "?"]],
             "give": ["list", "user"], "learnt from": "who uses c"}
    found = {"ways": [good, thief], "library": library}

    # a way of a collection that keeps taking what was right is tried last
    rows = feeling.appraise(
        {"learn": {"learnt": [{"case": good["learnt from"]}]},
         "kept": True, "judged": {}}, found, "0", before=[])
    for label in "123":
        rows += feeling.appraise({"learn": {"dropped": [
            {"case": thief["learnt from"], "way": thief,
             "costs": ["where is c?"]}]}}, found, label, before=rows)
    cells_ = feeling.cells(rows)
    kept, taking = feeling.prefer(cells_, library)([good, thief])
    out["a thief is tried last"] = {
        "the kept way": kept, "the thief": taking,
        "its collection feels": feeling.felt_as(cells_["collection:uses"]),
        "ok": kept > taking and
        feeling.valence(cells_["collection:uses"]) < 0}

    # a word nothing could be made of, three rounds running, is wanted first
    rows = feeling.appraise(
        {"learn": {"learnt": [{"case": good["learnt from"]}]},
         "kept": True, "judged": {}}, found, "0", before=[])
    for label in "123":
        rows += feeling.appraise({"learn": {"unsolved": [
            {"case": f"which is the dearest {label}?", "tried": 9,
             "unsaid": ["dearest"]}]}}, found, label, before=rows)
    first = feeling.wants(feeling.cells(rows))
    stuck = [one for one in first if one["feeling"] == "frustration"]
    out["a word that stops it is wanted"] = {
        "first want": first[0], "first of what it is stuck on":
        stuck[0] if stuck else None,
        "ok": bool(stuck) and stuck[0]["about"] == "word:dearest" and
        stuck[0]["strength"] == 3 and first[0]["about"] == "word:dearest"}

    # a way right every time is asked no more
    rows = []
    for label in "12345":
        rows += feeling.appraise({"asked": [
            {"way": good["learnt from"], "count": 40, "wrong": 0}]},
            found, label, before=rows)
    cells_ = feeling.cells(rows)
    out["a way always right is left be"] = {
        "feels": feeling.felt_as(cells_["way:" + good["learnt from"]]),
        "asked": feeling.asked_of(cells_)(good),
        "ok": feeling.asked_of(cells_)(good) == 0}
    out["ok"] = all(one["ok"] for one in out.values())
    return out


def no_hijack() -> dict:
    """Its own questions, and the cases it may look at, with its feelings in
    the world and without: every answer the same."""
    found = ways.load()
    of_code = [way for way in found["ways"] if way["from"] != "feelings"]
    found = {**found, "ways": of_code}
    cases = [case for case, _ in learn._cases("r1-seen")]

    def answers():
        asked = [said for _, said in curriculum.asked(found)]
        return asked, [_said(case, found) for case in cases]
    with_ = answers()
    with mock.patch.object(feeling, "rows", lambda cells_=None: []):
        without = answers()
    differ = sum(a != b for a, b in zip(with_[0] + with_[1],
                                        without[0] + without[1]))
    return {"own questions": len(with_[0]), "cases": len(with_[1]),
            "answers that differ": differ, "ok": differ == 0}


def replayed(label: str = "r1-seen") -> dict:
    """A saved measure said again by the ways alone: what the page had right
    by a way must be right offline, and nothing right may be taken wrongly."""
    found = ways.load()
    recorded = {json.dumps(row["turns"]): row for row in map(
        json.loads, (learn.OUT / f"{label}.jsonl").read_text(
            encoding="utf-8").splitlines())}
    out = Counter()
    wrong = []
    for case, verdict in learn._cases(label):
        row = recorded[json.dumps(case.turns)]
        by_way = "way" in str(row.get("part", ""))
        said = _said(case, found)
        good = said is not None and _right(case, said)
        if by_way and verdict == "right":
            out["right by a way then"] += 1
            out["... and right offline now"] += good
            if not good:
                wrong.append(case.turns[-1])
        elif verdict == "right" and said is not None and not good:
            out["right then, taken wrongly now"] += 1
            wrong.append(case.turns[-1])
        elif verdict != "right" and good:
            out["not right then, right offline now"] += 1
    return {**out, "to look at": wrong,
            "ok": out["right by a way then"] ==
            out["... and right offline now"] and
            not out["right then, taken wrongly now"]}


def silence() -> dict:
    """Every case of the conversation test said to the ways alone, as if no
    reader had read it: by area, how many they take, and of those how many
    they get right. A way that answers what is not a question of the project
    could not stand where the reader's routing does."""
    from research.v704 import suite
    found = ways.load()
    by: dict = {}
    taken_wrongly = []
    for case in suite.SUITE:
        said = _said(case, found)
        row = by.setdefault(case.area, Counter())
        row["cases"] += 1
        if said is None:
            continue
        row["taken"] += 1
        if _right(case, said):
            row["right"] += 1
        else:
            taken_wrongly.append((case.area, case.turns[-1], said[:90]))
    cases = sum(row["cases"] for row in by.values())
    taken = sum(row["taken"] for row in by.values())
    right = sum(row["right"] for row in by.values())
    return {"by area": {area: dict(row) for area, row in sorted(by.items())},
            "cases": cases, "taken": taken, "right": right,
            "taken wrongly": taken_wrongly,
            "precision where it speaks": round(right / taken, 3)
            if taken else None,
            "ok": taken == right}


def transfer() -> dict:
    """The ways alone on projects they were not learnt from: their own
    questions of library and garden (the truth worked out from the project),
    and HELD's cases of clinic -- as counts only."""
    from research.v704 import probes
    found = ways.load()
    learnt_from = sorted({way.get("fixture") for way in found["ways"]})
    own = Counter()
    for one, said in curriculum.asked(found, ("library", "garden")):
        own[one["fixture"]] += 1
        own[one["fixture"] + " right"] += curriculum.right(one, said)
    held = Counter()
    for case in probes.HELD:
        held["cases"] += 1
        if getattr(case.check, "changes", False):
            continue
        said = _said(case, found)
        if said is not None:
            held["taken"] += 1
            held["right"] += _right(case, said)
    return {"ways were learnt from": learnt_from, "own questions": dict(own),
            "clinic (HELD), the ways alone": dict(held),
            "ok": all(own[name] == own[name + " right"]
                      for name in ("library", "garden")) and
            held["taken"] == held["right"]}


CHECKS = (("1 order", order), ("2 every cell", every_cell),
          ("3 inflation", inflation), ("4 histories", histories),
          ("5 no hijack", no_hijack), ("6 replayed", replayed),
          ("7 silence", silence), ("8 transfer", transfer))


def main(argv=None) -> int:
    import argparse
    import time
    parser = argparse.ArgumentParser()
    parser.add_argument("only", nargs="*")
    options = parser.parse_args(argv)
    bad = []
    for name, check in CHECKS:
        if options.only and name.split()[0] not in options.only:
            continue
        start = time.time()
        try:
            found = check()
        except Exception as wrong:                  # noqa: BLE001
            found = {"ok": False, "failed": f"{type(wrong).__name__}: {wrong}"}
        ok = found.pop("ok")
        if not ok:
            bad.append(name)
        print(f"== {name}: {'ok' if ok else 'LOOK'}  "
              f"({time.time() - start:.1f}s)")
        print(json.dumps(found, indent=1, ensure_ascii=False, default=str))
    print("\nto look at:", ", ".join(bad) or "nothing")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
