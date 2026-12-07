"""What it feels about its own design (v706): each part of it -- a way, a
named step, a collection, a word it could make nothing of -- has a place on a
hexagonal grid of feeling, moved one cell by each thing that happens to it,
and what it feels there says what it wants to do next.

    python -m research.v706.feeling             what it feels, and wants
    python -m research.v706.feeling --seed r1   a round's report, felt

**The grid.** A cell is three whole numbers `(q, r, s)` that sum to nothing
(the cube coordinates of NeuroHex, Jacobson et al. 2026): a move is an
addition, how far two cells are is the largest difference, and no cell needs
putting right after a move. The six neighbours of the middle are the six
feelings, round the ring:

    satisfaction   it worked                 (+ valence)
    curiosity      something to learn here   (+ valence, + arousal)
    frustration    tried, and could not      (- valence, + arousal)
    doubt          it cost something         (- valence)
    boredom        nothing more here         (- valence, - arousal)
    trust          it holds, again           (+ valence, - arousal)

Each faces its opposite (satisfaction and doubt, curiosity and boredom,
frustration and trust), so what happens later can take a feeling back.
Valence is `q - r` and arousal `-s`: the two dimensions emotion knowledge is
laid out on (Ma et al. 2026). The ring a cell is on is how strongly it is
felt; the wedge, which feeling. A coarser cell (`coarse`, `mood`) is the mood
of many parts together.

**It only grows.** What happened is a line of `feelings.jsonl` (`feel`),
never changed; the cells are those lines gone through again (`cells`). No
model runs: an event is something the loop itself did (`appraise`).

**On the card** (`Grid`): a move is an addition, and additions may be made
in any order -- so the whole ledger is gone through in one scattered sum on
the GPU, and every part's feeling, strength, valence and arousal read off at
once; a search's candidates are all weighed in one product (`prefer`). The
functions above it (`moved`, `felt_as`, ...) say the same of one cell, and
the tests hold the two to each other. With no card it runs the same on the
processor.

**What a feeling is for** (`wants`): frustration at a word wants its meaning;
curiosity wants more questions asked there, boredom none; trust is tried
first where a search has nothing else to choose by (`prefer`). **It decides
nothing that is kept**: measuring does (`rsi`). A feeling chooses what is
tried.
"""
from __future__ import annotations

import json
from pathlib import Path

from research.v706 import queries as Q

PATH = Path(__file__).with_name("feelings.jsonl")

#: the six feelings, round the ring: each a neighbour of the middle
FEELINGS = {"satisfaction": (1, -1, 0), "curiosity": (1, 0, -1),
            "frustration": (0, 1, -1), "doubt": (-1, 1, 0),
            "boredom": (-1, 0, 1), "trust": (0, -1, 1)}
MIDDLE = (0, 0, 0)

#: what happened to a part of it -> the feeling it moves towards
APPRAISED = {
    "new": "curiosity",             # it has not been met before
    "learnt": "satisfaction",       # a search found it, and it answers
    "kept": "trust",                # the round it was learnt in measured better
    "general": "trust",             # ... and HELD, never looked at, gained
    "reverted": "doubt",            # the round did not measure better
    "dropped": "doubt",             # it took a case that was right, wrongly
    "unsolved": "frustration",      # searched, and nothing answered
    "wrong": "curiosity",           # a question of its own it got wrong
    "right": "trust",               # its own questions, all right
    "right again": "boredom",       # ... and they were all right before
}


# ---------------------------------------------------------------- the grid

def moved(cell: tuple, feeling: str, steps: int = 1) -> tuple:
    way = FEELINGS[feeling]
    return tuple(at + steps * by for at, by in zip(cell, way))


def distance(one: tuple, other: tuple) -> int:
    return max(abs(a - b) for a, b in zip(one, other))


def ring(cell: tuple) -> int:
    """How strongly: how many cells from the middle."""
    return distance(cell, MIDDLE)


def valence(cell: tuple) -> int:
    return cell[0] - cell[1]


def arousal(cell: tuple) -> int:
    return -cell[2]


def towards(cell: tuple, feeling: str) -> int:
    """How far a cell lies in a feeling's direction (twice it, whole)."""
    return sum(at * by for at, by in zip(cell, FEELINGS[feeling]))


def felt_as(cell: tuple) -> str | None:
    """The feeling whose wedge a cell is in; None in the middle."""
    if cell == MIDDLE:
        return None
    return max(FEELINGS, key=lambda name: towards(cell, name))


def coarse(cell: tuple, by: int) -> tuple:
    """The cell of a grid `by` times as coarse that this one falls in: each
    number divided and rounded, and the one rounded furthest set from the
    other two, so the three still sum to nothing."""
    exact = [at / by for at in cell]
    whole = [round(one) for one in exact]
    off = [abs(w - e) for w, e in zip(whole, exact)]
    worst = off.index(max(off))
    whole[worst] = -sum(one for at, one in enumerate(whole) if at != worst)
    return tuple(whole)


def mood(cells_: list) -> tuple:
    """Many cells as one, on the coarser grid that holds them: their sum, a
    power of two coarser for how many they are."""
    if not cells_:
        return MIDDLE
    by = 1
    while by < len(cells_):
        by *= 2
    return coarse(tuple(sum(one[at] for one in cells_) for at in range(3)),
                  by)


# -------------------------------------------------------------- the ledger

def events(path: Path | None = None) -> list:
    path = path or PATH
    if not path.exists():
        return []
    return [json.loads(line) for line in
            path.read_text(encoding="utf-8").splitlines() if line.strip()]


def feel(rows: list, path: Path | None = None) -> None:
    """What happened, written down after what was there: nothing is changed."""
    if not rows:
        return
    path = path or PATH
    with path.open("a", encoding="utf-8", newline="\n") as out:
        for row in rows:
            out.write(json.dumps(row, ensure_ascii=False) + "\n")


def cells(rows: list | None = None) -> dict:
    """{part: its cell}: the ledger gone through, a move an event."""
    grid = Grid.of(rows)
    return dict(zip(grid.parts, map(tuple, grid.cells.tolist())))


def _one_by_one(rows: list) -> dict:
    """`cells`, an event at a time with no card: what `Grid` is held to."""
    out: dict = {}
    for row in rows:
        feeling = APPRAISED.get(row["event"])
        if feeling:
            out[row["about"]] = moved(out.get(row["about"], MIDDLE), feeling)
    return out


class Grid:
    """Every part's cell at once, as whole numbers on the card: `parts` (in
    the order first met), `cells` [parts, 3]."""
    _kept: tuple = (None, None)

    def __init__(self, rows: list, cells_: dict | None = None):
        import torch
        self.torch = torch
        self.device = "cuda" if torch.cuda.is_available() else "cpu"
        self.ways = torch.tensor(list(FEELINGS.values()), dtype=torch.int32,
                                 device=self.device)
        if cells_ is not None:
            self.parts = list(cells_)
            self.cells = torch.tensor(
                [list(cells_[one]) for one in self.parts] or
                torch.zeros((0, 3)).tolist(), dtype=torch.int32,
                device=self.device).reshape(-1, 3)
        else:
            names = list(FEELINGS)
            moves = [(row["about"], names.index(APPRAISED[row["event"]]))
                     for row in rows if row["event"] in APPRAISED]
            self.parts = list(dict.fromkeys(about for about, _ in moves))
            at = {about: place for place, about in enumerate(self.parts)}
            where = torch.tensor([at[about] for about, _ in moves],
                                 dtype=torch.long, device=self.device)
            which = torch.tensor([way for _, way in moves],
                                 dtype=torch.long, device=self.device)
            # every move of the ledger in one sum: the order is nothing
            self.cells = torch.zeros(
                (len(self.parts), 3), dtype=torch.int32,
                device=self.device).index_add_(0, where, self.ways[which])
        self.at = {about: place for place, about in enumerate(self.parts)}

    @classmethod
    def of(cls, rows: list | None = None, cells_: dict | None = None):
        """The grid of some events, of some cells, or of the ledger -- which
        is gone through again only when it has grown."""
        if cells_ is not None:
            return cls([], cells_)
        if rows is not None:
            return cls(rows)
        stamp = (str(PATH), PATH.stat().st_size if PATH.exists() else -1)
        if cls._kept[0] != stamp:
            cls._kept = (stamp, cls(events()))
        return cls._kept[1]

    def read(self) -> dict:
        """{feeling, strength, valence, arousal}: a list each, a part a
        place; the feeling None in the middle."""
        cells_ = self.cells
        if not len(self.parts):
            return {"feeling": [], "strength": [], "valence": [],
                    "arousal": []}
        towards_ = (cells_[:, None, :] * self.ways[None, :, :]).sum(-1)
        # the first round the ring where two are alike, as `felt_as`
        first = self.torch.arange(len(FEELINGS) - 1, -1, -1,
                                  device=self.device)
        which = (towards_ * len(FEELINGS) + first).argmax(1).tolist()
        strength = cells_.abs().amax(1).tolist()
        names = list(FEELINGS)
        return {"feeling": [names[one] if strong else None
                            for one, strong in zip(which, strength)],
                "strength": strength,
                "valence": (cells_[:, 0] - cells_[:, 1]).tolist(),
                "arousal": (-cells_[:, 2]).tolist()}

    def apart(self):
        """How far each part's cell is from each other's: [parts, parts]."""
        return (self.cells[:, None, :] - self.cells[None, :, :]).abs().amax(-1)

    def weighed(self, made_of: list) -> list:
        """For each list of parts, the valence of them together: every one
        in a single product."""
        if not made_of:
            return []
        torch = self.torch
        has = torch.zeros((len(made_of), len(self.parts) + 1),
                          dtype=torch.float32, device=self.device)
        rows_ = [place for place, parts in enumerate(made_of)
                 for about in parts if about in self.at]
        columns = [self.at[about] for parts in made_of for about in parts
                   if about in self.at]
        if rows_:
            has[rows_, columns] = 1.0
        valence_ = torch.zeros(len(self.parts) + 1, device=self.device)
        valence_[:-1] = (self.cells[:, 0] - self.cells[:, 1]).float()
        return [int(one) for one in (has @ valence_).round().tolist()]


def part(sort: str, name: str) -> str:
    return f"{sort}:{name}"


def parts_of(way: dict, library: dict | None = None) -> list:
    """What a way is made of: itself, the collections it reads, the steps of
    the library it uses."""
    out = [part("way", way.get("learnt from") or json.dumps(
        [way["from"], way["steps"], way["give"]]))]
    out.append(part("collection", way["from"]))
    for step in Q.expanded(way["steps"], library or {}):
        if step[0] in ("linked", "unlinked"):
            out.append(part("collection", step[1]))
    for step in way["steps"]:
        if step[0] == "use":
            out.append(part("step", step[1]))
    return list(dict.fromkeys(out))


# ------------------------------------------------------------- appraising

def unsaid(text: str, world_: dict, answered: list) -> list:
    """The words of a message that say nothing of the project, and are in no
    message it has answered: what it could make nothing of (`dearest`). No
    word is listed: a word it has got past before is not what stopped it."""
    past = {word.lower() for one in answered for word in Q._words(one)}
    said = set()
    for rows in world_.values():
        fields = {key for row in rows[:1] for key in row}
        for field in fields:
            if Q.says(text, field):
                said.add(Q.said_as(text, field))
            value = Q.said_value(text, rows, field)
            if value is not None:
                said.add(Q.said_as(text, value))
    said = {word for one in said if one for word in one.split()}
    out = []
    for word in Q._words(text):
        word = word.lower()
        if len(word) > 2 and word not in said and word not in past and \
                word not in out:
            out.append(word)
    return out


def appraise(report: dict, found: dict, label: str = "",
             before: list | None = None) -> list:
    """A round's report (`rsi`) as the events its parts went through. Decides
    only: `feel` writes them."""
    before = events() if before is None else before
    met = {row["about"] for row in before}
    out = []

    def note(event, about, why=""):
        if about not in met:
            met.add(about)
            if not about.startswith(("word:", "case:")):
                out.append({"round": label, "event": "new", "about": about,
                            "why": why})
        out.append({"round": label, "event": event, "about": about,
                    "why": why})

    learnt = report.get("learn") or {}
    library = found.get("library") or {}
    by_text = {way.get("learnt from"): way for way in found.get("ways", ())}
    ways_ = []
    for one in learnt.get("learnt", ()):
        way = by_text.get(one["case"])
        if way is None:
            continue
        ways_.append(way)
        for about in parts_of(way, library):
            note("learnt", about, one["case"])
    for one in learnt.get("dropped", ()):
        for about in parts_of({**one["way"], "learnt from": one["case"]},
                              library)[1:]:
            note("dropped", about, "; ".join(one.get("costs", ())))
    for one in learnt.get("unsolved", ()):
        note("unsolved", part("case", one["case"]),
             f"{one.get('tried', 0)} tried")
        for word in one.get("unsaid", ()):
            note("unsolved", part("word", word), one["case"])
    for name in learnt.get("named", ()):
        if part("step", name) not in met:
            note("learnt", part("step", name), "steps several ways share")
    if "kept" in report and ways_:
        judged = report.get("judged") or {}
        general = bool((judged.get("held") or {}).get("gained"))
        for way in ways_:
            for about in parts_of(way, library):
                if report["kept"]:
                    note("kept", about, _measured(judged))
                    if general:
                        note("general", about, "HELD gained")
                else:
                    note("reverted", about, _measured(judged))
    for one in report.get("asked", ()):
        about = part("way", one["way"])
        if one["wrong"]:
            note("wrong", about, f"{one['wrong']} of {one['count']} of its "
                 f"own questions")
        else:
            again = any(row["about"] == about and row["event"] in
                        ("right", "right again") for row in before)
            note("right again" if again else "right", about,
                 f"all {one['count']} of its own questions")
    return out


def _measured(judged: dict) -> str:
    said = []
    for which in ("seen", "held", "core"):
        one = judged.get(which)
        if one:
            gained = one["gained"] if isinstance(one["gained"], int) else \
                len(one["gained"])
            lost = one["lost"] if isinstance(one["lost"], int) else \
                len(one["lost"])
            said.append(f"{which} +{gained} -{lost}")
    return ", ".join(said) or str(judged.get("failed", ""))


def tallied(asked: list, found: dict) -> list:
    """Its own questions (`curriculum.asked`) by the way each was made from:
    [{way, count, wrong}]."""
    from research.v706 import curriculum
    by: dict = {}
    for one, said in asked:
        way = found["ways"][one["way"]]
        row = by.setdefault(way.get("learnt from"), {
            "way": way.get("learnt from"), "count": 0, "wrong": 0})
        row["count"] += 1
        row["wrong"] += not curriculum.right(one, said)
    return list(by.values())


# ------------------------------------------- what it feels, as a collection

def rows(cells_: dict | None = None) -> list:
    """Its feelings as records of the world, for its ways to be asked:
    {about, sort, feeling, strength, valence, arousal}."""
    grid = Grid.of(cells_=cells_)
    read = grid.read()
    out = []
    for at, about in enumerate(grid.parts):
        if read["feeling"][at] is None:
            continue
        sort, _, name = about.partition(":")
        out.append({"about": name, "sort": sort,
                    "feeling": read["feeling"][at],
                    "strength": read["strength"][at],
                    "valence": read["valence"][at],
                    "arousal": read["arousal"][at]})
    return out


def questions(fixture: str = "rental", cells_: dict | None = None) -> list:
    """What it feels asked of it, as cases to learn a way from: the answer
    is the cell's."""
    from research.v704.suite import Conversation
    out = []
    for row in rows(cells_):
        if " " in row["about"] or row["sort"] == "case":
            continue
        check = (lambda turn, root, row=row: row["feeling"] in str(
            (turn.get("reply") or {}).get("text", "")).lower())
        check.about = f"says {row['feeling']!r}"
        out.append(Conversation(
            "feeling", [f"what is your feeling about {row['about']}?"],
            check, True, fixture))
    return out


# ------------------------------------------------------------------- wants

#: a feeling, and what it wants done about what it is felt of
WANTED = {"frustration": "find what it means",
          "curiosity": "ask more of it",
          "doubt": "ask more of it",
          "boredom": "ask no more of it",
          "trust": "try it first",
          "satisfaction": "try it first"}


def wants(cells_: dict | None = None) -> list:
    """What it wants to do next, the most strongly felt first:
    [{want, about, feeling, strength}]."""
    grid = Grid.of(cells_=cells_)
    read = grid.read()
    out = [{"want": WANTED[read["feeling"][at]], "about": about,
            "feeling": read["feeling"][at], "strength": read["strength"][at]}
           for at, about in enumerate(grid.parts)
           if read["feeling"][at] is not None]
    out.sort(key=lambda one: (-one["strength"], one["about"]))
    return out


def prefer(cells_: dict | None = None, library: dict | None = None):
    """ways -> how good it feels about what each is made of, all weighed at
    once: for a search to choose by where it has nothing else
    (`synth.candidates`)."""
    grid = Grid.of(cells_=cells_)

    def felt(ways_: list) -> list:
        return grid.weighed([parts_of(way, library)[1:] for way in ways_])
    return felt


def asked_of(cells_: dict | None = None):
    """way -> how many times the usual number of its own questions it wants
    asked of it: none where it is bored, twice where curious or in doubt."""
    cells_ = cells() if cells_ is None else cells_

    def times(way: dict) -> int:
        cell = cells_.get(part("way", way.get("learnt from") or ""))
        feeling = felt_as(cell) if cell else None
        return 0 if feeling == "boredom" else \
            2 if feeling in ("curiosity", "doubt") else 1
    return times


def said(cells_: dict | None = None) -> str:
    cells_ = cells() if cells_ is None else cells_
    lines = []
    for one in wants(cells_):
        cell = cells_[one["about"]]
        lines.append(f"{one['feeling']:12} {one['strength']}  "
                     f"{one['about']}  {cell}  -> {one['want']}")
    by: dict = {}
    for about, cell in cells_.items():
        by.setdefault(about.partition(":")[0], []).append(cell)
    for sort, some in sorted(by.items()):
        together = mood(some)
        lines.append(f"mood of its {sort}s ({len(some)}): "
                     f"{felt_as(together) or 'nothing yet'} {together}")
    return "\n".join(lines)


def main(argv=None) -> int:
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument("--seed", metavar="LABEL",
                        help="a round's report in conversations-out, felt")
    options = parser.parse_args(argv)
    if options.seed:
        from research.v706 import learn, ways
        if any(row.get("round") == options.seed for row in events()):
            raise SystemExit(f"{options.seed} is felt already")
        report = json.loads((learn.OUT / f"{options.seed}.rsi.json")
                            .read_text(encoding="utf-8"))
        feel(appraise(report, ways.load(), options.seed))
    print(said() or "it feels nothing yet")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
