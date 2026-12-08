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


def halves(known: int, total: int, fixtures: list, again=None) -> list:
    """What it is taught and what it is then asked, of the cases it may
    look at: each project's cases asked of a learner taught only the other
    projects' (three times over: a project it has not seen is what it is
    for), and some halvings of them all. With `again` (the places of cases
    said again in other words): taught every case as it is, it is asked
    those -- three times over as well: a wording it has not met is as much
    what it is for."""
    out = []
    if again is not None and again.any():
        taught = torch.arange(total) < known
        out.append((taught.to(K.DEVICE), again.to(K.DEVICE), 3))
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
            if not has and kind in K.COMPOSED and kind not in ADMITTED:
                continue        # a kind it has not composed is not there
            if not has and kind in K.PIECES and kind not in PIECES_ON:
                continue        # nor a piece the cache was not built with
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
                         ("near", (0.1, 0.15, 0.2, 0.25, 0.3, 0.35, 0.4,
                                   0.5, 0.6, 0.7))):
        for sure in sures:
            for extra in ((0.25, 0.5, 1.0, 2.0) if words == "on"
                          else WEIGHS):
                name = "smooth" if words == "on" else "weigh"
                for doubt in (DOUBTS if words == "near" else (0.0,)):
                    out.append((
                        f"ways told apart by words: {words}, {name} "
                        f"{extra}, speaking at {sure}" +
                        (f", a doubted way {doubt} surer" if doubt else ""),
                        {**learner, "words": words, "sure": sure,
                         name: extra, "doubt": doubt}))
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
#: how much surer a doubted way may have to be (0.0 alone: doubt does nothing)
DOUBTS = (0.0, 0.3, 0.5, 0.7)
#: boredom: how many pairs, or leaps, in a row that are no better before it
#: stops trying them (None: never bored)
BORED = 100
#: how alike two messages are: by shared words, each the same or the rare
#: ones more; as a small encoder reads them with the project's names left
#: blank (`read`); or the greater of that and shared words (`both`)
WEIGHS = ("even", "rare", "read", "both", "close", "closer")
#: the pieces of the old system the cache was built with (`--pieces`)
PIECES_ON: tuple = ()
#: the composed kinds taken into the language (`compose`)
ADMITTED: tuple = ()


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
                                               "smooth", "doubt") else key)
    return sorted(set(out))


class Feelings:
    """A cell of the hexagonal grid a case it may look at, on the card. Each
    round every case is asked of the learner as it is (taught the others):
    answered rightly it moves a step towards satisfaction, wrongly towards
    doubt; unanswered where some query there could be answers it, towards
    curiosity; unanswered where none could, towards frustration. What went
    before fades by half.

    Curiosity is what it wants to try: the kinds of condition and of giving
    that the right answers of the cases it is curious about are made of, and
    that it has not got, are judged first. Frustration is what it wants and
    cannot make: the cases no query of its language answers, which is what
    the language lacks. They choose what is tried -- never what is kept.
    HELD has no cell."""

    def __init__(self, cache, known: int, splits: list, numb: bool = False):
        #: numb: it feels, and what it feels chooses nothing (to compare)
        self.cache, self.splits, self.numb = cache, splits, numb
        rows, cases = cache.rows, len(cache.cases)
        self.known = torch.arange(cases, device=K.DEVICE) < known
        good = rows["right"] & rows["there"]
        #: the cases some query answers, and the kinds its answers are of
        self.can = torch.zeros(cases, dtype=torch.bool, device=K.DEVICE)
        self.can[rows["case"][good]] = True
        self.names = [f"cond {kind}" for kind in K.CONDS] + [
            f"give {kind}" for kind in K.GIVES]
        self.made_of = torch.zeros((cases, len(self.names)), device=K.DEVICE)
        for at in range(len(K.CONDS)):
            has = good & (((rows["conds"] >> at) & 1) == 1)
            self.made_of[rows["case"][has], at] = 1.0
        for at in range(len(K.GIVES)):
            has = good & (rows["give"] == at)
            self.made_of[rows["case"][has], len(K.CONDS) + at] = 1.0
        self.kinds = list(FEELINGS)
        self.towards = torch.tensor(list(FEELINGS.values()),
                                    dtype=torch.float, device=K.DEVICE)
        self.cells = torch.zeros((cases, 3), device=K.DEVICE)

    def feel(self, learner: dict) -> None:
        cases = len(self.cache.cases)
        right = torch.zeros(cases, dtype=torch.bool, device=K.DEVICE)
        wrong = torch.zeros_like(right)
        for taught, asked, _ in self.splits:
            said, good = self.cache.spoken(learner, taught, asked)
            right |= good
            wrong |= said & ~good
        index = self.kinds.index
        felt = torch.where(
            wrong, index("doubt"), torch.where(
                right, index("satisfaction"), torch.where(
                    self.can, index("curiosity"), index("frustration"))))
        self.cells = self.cells * 0.5 + self.towards[felt] * \
            self.known[:, None]

    def _felt(self, feeling: str):
        """How strongly each case feels it, where it is what it feels
        most (two feelings side by side on the ring share a direction)."""
        nearest = (self.cells @ self.towards.T).argmax(1)
        return self.cells.abs().amax(1) * (
            nearest == self.kinds.index(feeling))

    def _has(self, learner: dict) -> set:
        return {f"cond {kind}" for kind in learner["conds"]} | {
            f"give {kind}" for kind in learner["gives"]}

    def wants(self) -> dict:
        """Each kind it could take up: how much curiosity it would meet."""
        much = self._felt("curiosity") @ self.made_of
        return {name: round(float(much[at]), 2)
                for at, name in enumerate(self.names)}

    def wanted(self, learner: dict, changes: list) -> list:
        """How much each change is wanted: a kind taken up, by the
        curiosity it would meet; anything else, not at all."""
        if self.numb:
            return [0.0] * len(changes)
        wants, has = self.wants(), self._has(learner)
        return [max((wants.get(part, 0.0) for part in some
                     if part not in has), default=0.0) for some in changes]

    def read(self, learner: dict) -> dict:
        nearest = (self.cells @ self.towards.T).argmax(1)
        strong = self.cells.abs().amax(1) >= 0.05
        count = {kind: int((strong & self.known & (nearest == at)).sum())
                 for at, kind in enumerate(self.kinds)}
        has = self._has(learner)
        lacking: dict = {}
        frustrated = (self._felt("frustration") > 0.5).nonzero().flatten()
        for at in frustrated.tolist():
            case = self.cache.cases[at]
            lacking.setdefault(getattr(case, "area", "") or "other",
                               []).append(case.turns[-1])
        return {"cases that feel": {kind: some for kind, some in
                                    count.items() if some},
                "wants to try": {name: much for name, much in sorted(
                    self.wants().items(), key=lambda one: -one[1])
                    if much >= 0.5 and name not in has},
                "wants and cannot make": {
                    area: {"cases": len(some), "such as": some[:3]}
                    for area, some in sorted(
                        lacking.items(), key=lambda one: -len(one[1]))}}


def held_out(cache, learner: dict, known: int, held: int = 0) -> dict:
    """The learner taught all it may look at, and asked HELD (the `held`
    cases after those it may look at; all the rest where not said)."""
    total = len(cache.cases)
    taught = torch.zeros(total, dtype=torch.bool, device=K.DEVICE)
    taught[:known] = True
    asked = ~taught
    if held:
        asked = torch.zeros_like(taught)
        asked[known:known + held] = True
    shapes, origin, _ = cache.taught(learner, taught)
    if not len(shapes):
        return {"ways": 0, "known right": 0, "held right": 0,
                "held wrong": 0, "of": int(asked.sum()), "shapes": []}
    said, right, _ = cache.answer(learner, shapes, origin, taught, taught)
    out = cache.judge(learner, taught, asked)
    return {"ways": out["ways"],
            "known right": int(right.sum()),
            "known wrong": int((said & ~right).sum()),
            "held right": out["right"], "held wrong": out["wrong"],
            "of": int(asked.sum()),
            "shapes": [cache.read(one)
                       for one in torch.unique(shapes).tolist()]}


def compose(cache, feelings, known: int, say=print) -> tuple:
    """The kinds it composes out of frustration: the cases no query of its
    language answers are worked out again with every kind it could compose
    (`K.COMPOSED`), and a kind is taken into the language where it answers
    one of them."""
    frustrated = [at for at in (feelings._felt("frustration") > 0.5)
                  .nonzero().flatten().tolist() if at < known]
    if not frustrated:
        return ()
    probe = K.Cache([cache.cases[at] for at in frustrated], K.COMPOSED)
    good = probe.rows["right"] & probe.rows["there"]
    out = []
    for kind in K.COMPOSED:
        has = good & (((probe.rows["conds"] >> K.CONDS.index(kind)) & 1) == 1)
        answered = torch.unique(probe.rows["case"][has]).tolist()
        if answered:
            say(f"composed `{kind}`: answers {len(answered)} of "
                f"{len(frustrated)} cases it could not, such as "
                f"{[probe.cases[at].turns[-1] for at in answered[:3]]}")
        if len(answered) >= 2:
            out.append(kind)
    return tuple(out)


def improve(cache, learner: dict, splits: list, say=print,
            feelings=None, deep: bool = True) -> tuple:
    chance = random.Random(707)
    best, shown = score(cache, learner, splits)
    history = [{"round": 0, "score": best, **shown}]
    if feelings is not None:
        feelings.feel(learner)
    say(f"round 0: score {best} {shown}")
    while True:
        start = time.time()
        tried = []
        some = moves(learner)
        for at, (what, changed) in enumerate(some):
            found, shown = score(cache, changed, splits)
            tried.append((found, what, changed, shown))
            if feelings is not None and (at + 1) % BATCH == 0 and \
                    max(one[0] for one in tried) > best:
                break
        tried.sort(key=lambda one: one[0], reverse=True)
        judged = len(tried)
        if tried[0][0] <= best and not deep:
            say(f"no one change is better among {judged}")
            return learner, history
        if tried[0][0] <= best:
            # no single change is better: the likeliest, two at a time
            pairs, since = [], 0
            for (_, a, first, _), (_, b, _, _) in itertools.combinations(
                    tried[:PAIRED], 2):
                second = dict(moves(first)).get(b)
                if second is not None:
                    found, shown = score(cache, second, splits)
                    pairs.append((found, f"{a}; {b}", second, shown))
                    since = 0 if found > best else since + 1
                    if BORED and since >= BORED:
                        break
            judged += len(pairs)
            pairs.sort(key=lambda one: one[0], reverse=True)
            if not pairs or pairs[0][0] <= best:
                # nor any pair: leaps of several changes at once. The first
                # change of a leap is one it is curious about (a kind the
                # cases it could answer and does not are made of), the rest
                # by chance; the first leap that is better is taken, and
                # after enough of them in a row that are not it is bored of
                # leaping and stops
                curious = feelings is not None and not feelings.numb
                leaps = []
                for _ in range(LEAPS):
                    there, said = learner, []
                    for step in range(chance.randint(2, FAR)):
                        some = moves(there)
                        if curious and not step:
                            want = feelings.wanted(there, [
                                parts(there, changed) for _, changed in some])
                            what, there = chance.choices(
                                some, weights=[one + 0.01 for one in want])[0]
                        else:
                            what, there = chance.choice(some)
                        said.append(what)
                    found, shown = score(cache, there, splits)
                    leaps.append((found, "; ".join(said), there, shown))
                    if found > best or (BORED and len(leaps) >= BORED):
                        break
                judged += len(leaps)
                leaps.sort(key=lambda one: one[0], reverse=True)
                if leaps[0][0] <= best:
                    say(f"nothing better among {judged} changes "
                        f"({round(time.time() - start, 1)}s): done")
                    return learner, history
                pairs = leaps
            tried = pairs
        best, what, learner, shown = tried[0]
        if feelings is not None:
            feelings.feel(learner)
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
                        help="what it feels of its cases chooses what is "
                             "judged first")
    parser.add_argument("--pieces", nargs="*", default=[],
                        choices=list(K.PIECES),
                        help="the pieces of the old system it may take up")
    parser.add_argument("--numb", action="store_true",
                        help="judged in batches as with --feel, in the "
                             "order they come: what --feel is compared to")
    parser.add_argument("--again", action="store_true",
                        help="cases said again in other words are part of "
                             "what it is scored on (`again.MEASURED`)")
    options = parser.parse_args(argv)
    start = time.time()
    known, held = cases()
    reworded = []
    if options.again:
        from research.v707 import again
        reworded = again.cases(known, again.MEASURED)[0]
    everything = known + held + reworded
    global PIECES_ON
    PIECES_ON = pieces = tuple(options.pieces)
    cache = K.Cache(everything, (), pieces)
    print(f"{len(known)} cases it may look at, {len(held)} held; "
          f"{cache.size} queries worked out in "
          f"{round(time.time() - start, 1)}s on {K.DEVICE}")
    splits = halves(len(known), len(cache.cases),
                    [one.fixture for one in cache.cases],
                    torch.arange(len(everything)) >= len(known) + len(held))
    before = held_out(cache, K.LEARNER, len(known), len(held))
    brief = lambda one: {key: value for key, value in one.items()  # noqa
                         if key != "shapes"}
    feelings = Feelings(cache, len(known), splits, options.numb) if \
        options.feel or options.numb else None
    learner, history = improve(cache, dict(K.LEARNER), splits,
                               feelings=feelings, deep=not options.feel)
    composed = ()
    if options.feel:
        # what frustrates it, it composes new kinds for; and goes on, with
        # those in its language
        print("held, before composing:",
              brief(held_out(cache, learner, len(known), len(held))))
        composed = compose(cache, feelings, len(known))
        if composed:
            global ADMITTED
            ADMITTED = composed
            cache = K.Cache(everything, composed, pieces)
            print(f"{cache.size} queries with {composed}")
            feelings = Feelings(cache, len(known), splits)
        learner, more = improve(cache, learner, splits, feelings=feelings)
        history += more[1:]
    if feelings is not None:
        felt = feelings.read(learner)
        print("what it feels of its cases:", json.dumps({
            **felt, "wants and cannot make": {
                area: one["cases"] for area, one in
                felt["wants and cannot make"].items()}}))
    after = held_out(cache, learner, len(known), len(held))
    print("the learner it started as:", json.dumps(K.LEARNER))
    print("  taught all it may look at, asked HELD:", brief(before))
    print("the learner it made of itself:", json.dumps(learner))
    print("  taught all it may look at, asked HELD:", brief(after))
    print(f"{round(time.time() - start)}s in all")
    if not options.dry:
        PATH.write_text(json.dumps({
            "learner": learner, "composed": list(composed),
            "pieces": list(pieces), "again": bool(options.again),
            "started as": K.LEARNER, "history": history,
            "held, as it started": brief(before),
            "held, as it made itself": brief(after),
            "feelings": feelings.read(learner) if feelings is not None
            else None,
            "ways": after["shapes"]}, indent=1) + "\n", encoding="utf-8")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
