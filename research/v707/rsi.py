"""The loop (v707): the learner changes itself, and keeps a change only where
it then learns better.

    python -m research.v707.rsi            run it; learner.json is what it kept
    python -m research.v707.rsi --dry      run it, write nothing

A learner is judged by what it was built for: taught half of the cases it
may look at, how many of the other half does it answer, and how many does it
get wrong (`score`: right, less twice the wrong -- over each project's cases asked
of a learner taught only the others', and some halvings of them all). A change is one move on the
learner's own description (`moves`): a kind of condition or of giving taken
up or dropped, the order its candidates are tried in, how much of a message
a way must use, how like its own message another must be. Each round every
move is judged -- a few hundredths of a second each, on the card -- and the
best is kept if it is better; where no single move is, the best pairs are
tried; where no pair is, some hundreds of leaps of two to four moves at
once, by chance. It stops when nothing is better.

HELD (clinic) is never looked at and chooses nothing: the learner it started
as and the learner it ends as are each taught all the cases it may look at
and asked HELD, and that is reported as the evidence of whether what it did
to itself is general.
"""
from __future__ import annotations

import itertools
import json
import random
import time
from pathlib import Path

import torch

from research.v707 import kernel as K

PATH = Path(__file__).with_name("learner.json")
HALVINGS, PAIRED = 2, 16
#: where no change or pair is better: how many leaps of several changes at
#: once are judged, and how many changes a leap is at most
LEAPS, FAR = 300, 4


def cases() -> tuple:
    from research.v707 import cases as written
    return written.known(), written.held()


def halves(known: int, total: int, fixtures: list) -> list:
    """What it is taught and what it is then asked, of the cases it may
    look at: each project's cases asked of a learner taught only the other
    projects' (three times over: a project it has not seen is what it is
    for), and some halvings of them all."""
    out = []
    for name in sorted(set(fixtures[:known])):
        asked = torch.tensor([at < known and fixtures[at] == name
                              for at in range(total)])
        taught = torch.tensor([at < known and fixtures[at] != name
                               for at in range(total)])
        if asked.any() and taught.any():
            out.append((taught.to(K.DEVICE), asked.to(K.DEVICE), 3))
    chance = torch.Generator().manual_seed(707)
    for _ in range(HALVINGS):
        order = torch.randperm(known, generator=chance)
        one = torch.zeros(total, dtype=torch.bool)
        one[order[:known // 2]] = True
        other = torch.zeros(total, dtype=torch.bool)
        other[order[known // 2:]] = True
        out += [(one.to(K.DEVICE), other.to(K.DEVICE), 1),
                (other.to(K.DEVICE), one.to(K.DEVICE), 1)]
    return out


def score(cache, learner: dict, splits: list) -> tuple:
    right = wrong = tried = count = 0
    for taught, asked, times in splits:
        found = cache.judge(learner, taught, asked)
        right += times * found["right"]
        wrong += times * found["wrong"]
        tried += times * found["tried"]
        count += times
    return right - 2 * wrong, {
        "right": round(right / count, 2), "wrong": round(wrong / count, 2),
        "tried": round(tried / count)}


def moves(learner: dict) -> list:
    """Every single change of a learner: (what it is, the learner changed)."""
    out = []
    for name, pool in (("conds", K.CONDS), ("gives", K.GIVES)):
        for kind in pool:
            has = kind in learner[name]
            if has and len(learner[name]) == 1:
                continue
            out.append((f"{'drop' if has else 'take up'} {name[:-1]} {kind}",
                        {**learner, name: [one for one in learner[name]
                                           if one != kind] if has
                         else learner[name] + [kind]}))
    for most in (1, 2, 3):
        out.append((f"at most {most} conditions", {**learner, "most": most}))
    for left in (0, 1, 2, 31):
        out.append((f"may leave {left} said words unused",
                    {**learner, "left": left}))
    for alike in (0.0, 0.2, 0.34, 0.5, 0.67, 0.8, 1.0):
        out.append((f"speaks to messages {alike} like its own",
                    {**learner, "alike": alike}))
    # how ways are told apart is one choice: by what, weighed how, and
    # how much it must say
    out.append(("ways told apart by words: off", {**learner, "words": "off"}))
    for words, sures in (("on", (-2.0, -1.0, 0.0, 0.5, 1.0, 2.0)),
                         ("near", (0.1, 0.2, 0.25, 0.3, 0.35, 0.4, 0.5))):
        for sure in sures:
            for extra in ((0.25, 0.5, 1.0, 2.0) if words == "on"
                          else ("even", "rare")):
                name = "smooth" if words == "on" else "weigh"
                out.append((f"ways told apart by words: {words}, {name} "
                            f"{extra}, speaking at {sure}",
                            {**learner, "words": words, "sure": sure,
                             name: extra}))
    for empty in ("silent", "next"):
        out.append((f"a way that finds nothing: {empty}",
                    {**learner, "empty": empty}))
    for size in range(1, len(K.ORDERS) + 1):
        for order in itertools.permutations(K.ORDERS, size):
            out.append((f"tries in order of {', '.join(order)}",
                        {**learner, "order": list(order)}))
    return [(what, changed) for what, changed in out if changed != learner]


# ------------------------------------------------------------- what it feels

#: six feelings round a hexagon (cube coordinates, q + r + s = 0): how good
#: one is, is q - r; how stirred, -s
FEELINGS = {"satisfaction": (1, -1, 0), "curiosity": (1, 0, -1),
            "frustration": (0, 1, -1), "doubt": (-1, 1, 0),
            "boredom": (-1, 0, 1), "trust": (0, -1, 1)}
#: how many changes are judged before it looks whether one is better
BATCH = 24


def parts(before: dict, after: dict) -> list:
    """The parts of the learner a change touches."""
    out = []
    for key in before:
        if before[key] == after[key]:
            continue
        if key in ("conds", "gives"):
            out += [f"{key[:-1]} {kind}" for kind in
                    set(before[key]) ^ set(after[key])]
        else:
            out.append("told apart" if key in ("words", "sure", "weigh",
                                               "smooth") else key)
    return sorted(set(out))


class Feelings:
    """A cell of the hexagonal grid a part of the learner, on the card:
    what happened to the changes that touched it moves the cell a step
    towards a feeling, and every round all of it fades by half. They choose
    what is judged first -- never what is kept."""

    def __init__(self, numb: bool = False):
        #: numb: it feels, and what it feels chooses nothing (to compare)
        self.numb = numb
        names = [f"cond {kind}" for kind in K.CONDS] +             [f"give {kind}" for kind in K.GIVES] +             ["order", "most", "left", "alike", "told apart", "empty"]
        self.at = {name: place for place, name in enumerate(names)}
        self.towards = torch.tensor(list(FEELINGS.values()),
                                    dtype=torch.float, device=K.DEVICE)
        self.kinds = list(FEELINGS)
        # nothing has been tried: it is curious about all of it
        self.cells = self.towards[self.kinds.index("curiosity")].repeat(
            len(names), 1)

    def feel(self, events: list) -> None:
        """[(part, feeling)], folded in at once: steps on the grid commute."""
        if events:
            where = torch.tensor([self.at[part] for part, _ in events],
                                 device=K.DEVICE)
            what = self.towards[torch.tensor(
                [self.kinds.index(feeling) for _, feeling in events],
                device=K.DEVICE)]
            # a part many changes touch feels no more for that: the mean
            # of its steps, not their sum
            steps = torch.zeros_like(self.cells).index_add_(0, where, what)
            count = torch.zeros(len(self.cells), device=K.DEVICE).index_add_(
                0, where, torch.ones(len(where), device=K.DEVICE))
            self.cells += steps / count.clamp(min=1)[:, None]

    def fade(self) -> None:
        self.cells *= 0.5

    def wanted(self, changes: list) -> list:
        """How much each change is wanted: how good it feels about the
        parts it touches (q - r), the best of them."""
        if self.numb:
            return [0.0] * len(changes)
        good = (self.cells[:, 0] - self.cells[:, 1]).tolist()
        return [max(good[self.at[part]] for part in some) for some in changes]

    def read(self) -> dict:
        strength = self.cells.abs().amax(1)
        nearest = (self.cells @ self.towards.T).argmax(1)
        return {name: {"feeling": self.kinds[int(nearest[place])],
                       "strength": round(float(strength[place]), 2),
                       "good": round(float(self.cells[place, 0] -
                                           self.cells[place, 1]), 2)}
                for name, place in self.at.items()
                if float(strength[place]) >= 0.05}


def held_out(cache, learner: dict, known: int) -> dict:
    """The learner taught all it may look at, and asked HELD."""
    total = len(cache.cases)
    taught = torch.zeros(total, dtype=torch.bool, device=K.DEVICE)
    taught[:known] = True
    shapes, origin, _ = cache.taught(learner, taught)
    if not len(shapes):
        return {"ways": 0, "known right": 0, "held right": 0,
                "held wrong": 0, "of": total - known, "shapes": []}
    said, right, _ = cache.answer(learner, shapes, origin, taught, taught)
    out = cache.judge(learner, taught, ~taught)
    return {"ways": out["ways"],
            "known right": int(right.sum()),
            "known wrong": int((said & ~right).sum()),
            "held right": out["right"], "held wrong": out["wrong"],
            "of": total - known,
            "shapes": [cache.read(one)
                       for one in torch.unique(shapes).tolist()]}


def improve(cache, learner: dict, splits: list, say=print,
            feelings=None) -> tuple:
    chance = random.Random(707)
    best, shown = score(cache, learner, splits)
    history = [{"round": 0, "score": best, **shown}]
    say(f"round 0: score {best} {shown}")
    while True:
        start = time.time()
        tried = []
        some = moves(learner)
        if feelings is not None:
            # what it wants most is judged first, and where a batch holds
            # something better the rest is left unjudged
            want = feelings.wanted([parts(learner, changed)
                                    for _, changed in some])
            some = [some[at] for at in sorted(
                range(len(some)), key=lambda at: -want[at])]
        for at, (what, changed) in enumerate(some):
            found, shown = score(cache, changed, splits)
            tried.append((found, what, changed, shown))
            if feelings is not None and (at + 1) % BATCH == 0 and                     max(one[0] for one in tried) > best:
                break
        if feelings is not None:
            feelings.feel([
                (part, "satisfaction" if found > best else
                 "boredom" if found == best else "frustration")
                for found, _, changed, _ in tried
                for part in parts(learner, changed)])
        tried.sort(key=lambda one: one[0], reverse=True)
        judged = len(tried)
        if tried[0][0] <= best:
            # no single change is better: the likeliest, two at a time
            pairs = []
            for (_, a, first, _), (_, b, _, _) in itertools.combinations(
                    tried[:PAIRED], 2):
                second = dict(moves(first)).get(b)
                if second is not None:
                    found, shown = score(cache, second, splits)
                    pairs.append((found, f"{a}; {b}", second, shown))
            judged += len(pairs)
            pairs.sort(key=lambda one: one[0], reverse=True)
            if not pairs or pairs[0][0] <= best:
                # nor any pair: leaps of several changes at once, by chance
                leaps = []
                for _ in range(LEAPS):
                    there, said = learner, []
                    for _ in range(chance.randint(2, FAR)):
                        what, there = chance.choice(moves(there))
                        said.append(what)
                    found, shown = score(cache, there, splits)
                    leaps.append((found, "; ".join(said), there, shown))
                judged += len(leaps)
                leaps.sort(key=lambda one: one[0], reverse=True)
                if leaps[0][0] <= best:
                    say(f"nothing better among {judged} changes "
                        f"({round(time.time() - start, 1)}s): done")
                    return learner, history
                pairs = leaps
            tried = pairs
        if feelings is not None:
            feelings.feel([(part, "trust")
                           for part in parts(learner, tried[0][2])])
            feelings.fade()
        best, what, learner, shown = tried[0]
        history.append({"round": len(history), "change": what,
                        "score": best, **shown, "judged": judged,
                        "seconds": round(time.time() - start, 1)})
        say(f"round {len(history) - 1}: kept `{what}` -> score {best} "
            f"{shown} ({judged} judged, {history[-1]['seconds']}s)")


def main(argv=None) -> int:
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument("--dry", action="store_true")
    parser.add_argument("--feel", action="store_true",
                        help="what it feels of its parts chooses what is "
                             "judged first")
    parser.add_argument("--numb", action="store_true",
                        help="judged in batches as with --feel, in the "
                             "order they come: what --feel is compared to")
    options = parser.parse_args(argv)
    start = time.time()
    known, held = cases()
    cache = K.Cache(known + held)
    print(f"{len(known)} cases it may look at, {len(held)} held; "
          f"{cache.size} queries worked out in "
          f"{round(time.time() - start, 1)}s on {K.DEVICE}")
    splits = halves(len(known), len(cache.cases),
                    [one.fixture for one in cache.cases])
    before = held_out(cache, K.LEARNER, len(known))
    feelings = Feelings(options.numb) if options.feel or options.numb         else None
    learner, history = improve(cache, dict(K.LEARNER), splits,
                               feelings=feelings)
    if feelings is not None:
        print("what it feels of its parts:", json.dumps(feelings.read()))
    after = held_out(cache, learner, len(known))
    brief = lambda one: {key: value for key, value in one.items()  # noqa
                         if key != "shapes"}
    print("the learner it started as:", json.dumps(K.LEARNER))
    print("  taught all it may look at, asked HELD:", brief(before))
    print("the learner it made of itself:", json.dumps(learner))
    print("  taught all it may look at, asked HELD:", brief(after))
    print(f"{round(time.time() - start)}s in all")
    if not options.dry:
        PATH.write_text(json.dumps({
            "learner": learner, "started as": K.LEARNER, "history": history,
            "held, as it started": brief(before),
            "held, as it made itself": brief(after),
            "feelings": feelings.read() if feelings is not None else None,
            "ways": after["shapes"]}, indent=1) + "\n", encoding="utf-8")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
