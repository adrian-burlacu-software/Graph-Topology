"""Does it grow? (v706) The whole loop run from nothing, offline, in minutes:
the one check of the design that needs no server and no card.

    python -m research.v706.grow            from no ways at all, plain and with wants
    python -m research.v706.grow --rounds 8

It starts with no ways. Each round it learns from what it cannot answer --
the cases it may look at, and its own questions it gets wrong -- then
takes out each new way that answers a case it may look at wrongly
(`pruned`), measures itself with the ways alone, and keeps the round only
where the
loop's rule holds: SEEN gained, and nothing lost on SEEN, on HELD (clinic,
counted, never looked at) or on the conversation test (where a way that
speaks must be right). It stops at the first round that is not kept or
learns nothing. Nothing is written: `ways.json` and the feelings' ledger
are not touched.

What it says about the design:

    the curve rises round after round   it grows forward; what is tried first matters
    it rises once, then stops           what it can learn is what stops it, not the loop
    a round is not kept                 what it learns costs what it had

Only the answering by ways is measured: the reader and the page are not in
it. That is what makes it minutes and not hours.
"""
from __future__ import annotations

import json
import time

from research.v706 import curriculum, feeling, learn, ways
from research.v706.checks import _right, _said


def _cases() -> dict:
    from research.v704 import probes, suite
    asked = lambda cases: [one for one in cases  # noqa: E731
                           if not getattr(one.check, "changes", False)]
    return {"seen": asked(probes.SEEN), "held": asked(probes.HELD),
            "talk": list(suite.SUITE),
            "known": [one for one in asked(suite.known()) if one.project]}


def measured(found: dict, cases: dict) -> dict:
    """The ways alone on SEEN, HELD and the conversation test: the cases
    right (by place), and those taken and answered wrong."""
    out = {}
    for which in ("seen", "held", "talk"):
        right, wrong = set(), set()
        for at, case in enumerate(cases[which]):
            said = _said(case, found) if found["ways"] else None
            if said is None:
                continue
            (right if _right(case, said) else wrong).add(at)
        out[which] = {"right": right, "wrong": wrong,
                      "of": len(cases[which])}
    return out


def pruned(found: dict, cases: dict, since: int) -> int:
    """The ways learnt this round (from place `since`) that answer a case it
    may look at wrongly, taken out -- again and again, since another may
    then take the case: a way fitted to one question that speaks to others
    it gets wrong reaches too far. How many were taken out. HELD is never
    asked."""
    from research.v706 import queries as Q
    out = 0
    while True:
        reaching = set()
        for case in cases["seen"] + cases["talk"]:
            world_ = learn.world_of(case)
            chosen = ways.choose(case.turns[-1], world_, found)
            if chosen is None:
                continue
            rows, value = Q.run(chosen[1], world_)
            if Q.empty(chosen[1], value):
                continue
            at = found["ways"].index(chosen[0])
            if at >= since and not _right(case, Q.said(chosen[1], rows,
                                                       value)):
                reaching.add(at)
        if not reaching:
            return out
        for at in sorted(reaching, reverse=True):
            del found["ways"][at]
        out += len(reaching)


def _line(found: dict, got: dict, more: dict) -> dict:
    return {"ways": len(found["ways"]), "named steps": len(found["library"]),
            **{which: f"{len(got[which]['right'])} right, "
                      f"{len(got[which]['wrong'])} wrong of "
                      f"{got[which]['of']}"
               for which in ("seen", "held", "talk")}, **more}


def grow(rounds: int = 6, wants: bool = False) -> list:
    cases = _cases()
    found = {"ways": [], "library": {}}
    felt: list = []                 # its feelings, in memory only
    got = measured(found, cases)
    curve = [_line(found, got, {"round": 0})]
    for number in range(1, rounds + 1):
        start = time.time()
        before = json.dumps(found)
        cells_ = feeling.cells(felt) if wants else None
        asked = curriculum.asked(
            found, [name for name in curriculum.PROJECTS if name != "own"],
            feeling.asked_of(cells_) if wants else None) \
            if found["ways"] else []
        more = curriculum.failures(found, asked)
        right = [one for one in cases["known"]
                 if found["ways"] and (said := _said(one, found)) is not None
                 and _right(one, said)]
        failed = [one for one in cases["known"] if one not in right] + more
        report = learn.learn_from(
            found, right, failed,
            feeling.prefer(cells_, found["library"]) if wants else None)
        taken_out = pruned(found, cases, len(json.loads(before)["ways"]))
        now = measured(found, cases)
        lost = {which: sorted(got[which]["right"] - now[which]["right"])
                for which in ("seen", "talk")}
        newly_wrong = {which: sorted(now[which]["wrong"] -
                                     got[which]["wrong"])
                       for which in ("seen", "talk")}
        kept = bool(now["seen"]["right"] - got["seen"]["right"]) and \
            not any(lost.values()) and not any(newly_wrong.values()) and \
            len(now["held"]["right"]) >= len(got["held"]["right"]) and \
            len(now["held"]["wrong"]) <= len(got["held"]["wrong"])
        tried = [one["tried"] for one in report["learnt"]]
        line = {"round": number, "learnt": len(report["learnt"]),
                "tried a way learnt": round(sum(tried) / len(tried), 1)
                if tried else None,
                "dropped": len(report["dropped"]),
                "reached too far": taken_out,
                "unsolved": len(report["unsolved"]),
                "own questions": f"{len(asked) - len(more)} right of "
                                 f"{len(asked)}",
                "kept": kept, "seconds": round(time.time() - start)}
        if not kept:
            line["why not"] = {
                "seen gained": len(now["seen"]["right"] -
                                   got["seen"]["right"]),
                "lost": {key: len(value) for key, value in lost.items()},
                "newly wrong": {key: [cases[key][at].turns[-1]
                                      for at in value][:5]
                                for key, value in newly_wrong.items()
                                if key != "held"}}
        felt += feeling.appraise(
            {"learn": report, "kept": kept, "judged": {
                "held": {"gained": len(now["held"]["right"]) -
                         len(got["held"]["right"]), "lost": 0}},
             "asked": feeling.tallied(asked, json.loads(before))
             if asked else []}, found, str(number), before=felt)
        if kept:
            got = now
        else:
            found = json.loads(before)
        curve.append(_line(found, got, line))
        if not kept or not report["learnt"]:
            break
    if wants:
        curve.append({"wants at the end": [
            f"{one['feeling']} {one['strength']}: {one['about']} -> "
            f"{one['want']}" for one in feeling.wants(feeling.cells(felt))
            if one["feeling"] in ("frustration", "curiosity", "doubt")][:8]})
    return curve


def main(argv=None) -> int:
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument("--rounds", type=int, default=6)
    options = parser.parse_args(argv)
    for name, wants in (("plain", False), ("with wants", True)):
        print(f"== {name}")
        for line in grow(options.rounds, wants):
            print(json.dumps(line, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
