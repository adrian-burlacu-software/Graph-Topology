"""A small proposer of ways (v706): a transformer of its own, taught from
nothing but its own solved questions, that says which of a search's
candidates to try first. It proposes; running the candidate and the case's
check still decide (`synth.solve`), and measuring decides what is kept.

    python -m research.v706.proposer data      its questions, every candidate tried  (minutes, no card)
    python -m research.v706.proposer measure   taught and measured, held out by project and by way
    python -m research.v706.proposer train     taught on all of it -> llm/proposer-ways

**What it reads.** Not English and not code: the message with what it says
of the project put in its field's place (`list the <kind> in <file>` -- the
words left are the ones whose meaning is to be learnt: `list`, `how many`,
`does`), and a candidate as the steps of the query language (`from:symbols
is:kind is:file give:list gives:name`). Fields of a project's own data are
one token, so nothing of one project is learnt by name.

**Its feelings are in it.** The cell of what a candidate is made of
(`feeling.mood` of its parts) goes in beside the first token: the three
numbers, and how far it lies towards each of the six feelings.

**What it is taught from** (`data`): its own questions (`curriculum`), the
truth worked out from the project; every candidate of each is run and
marked right or not. No teacher, no model's label.

**Whether it is any use** (`measure`): the place of the first right
candidate, in the search's own order and in the proposer's -- on a project
it was not taught (`garden`), and on the questions of each way with that
way's questions all held out (a kind of question it has seen no answer to).
"""
from __future__ import annotations

import json
import random
import time
from pathlib import Path

from research.v706 import curriculum, feeling, synth, ways
from research.v706 import queries as Q

ROOT = Path(__file__).resolve().parents[2]
DATA = ROOT / "state" / "v706-proposer-data.json"
OUT = ROOT / "llm" / "proposer-ways"

#: the fields every project's code has; any other is a project's own data
FIELDS = {"name", "kind", "file", "line", "lines", "doc", "value", "owner",
          "user", "use", "test", "raise", "call", "of", "param", "about",
          "sort", "feeling", "strength", "valence", "arousal"}
WIDTH, HEADS, LAYERS, LONGEST = 96, 4, 2, 48
EPOCHS, AGAINST, RATE = 40, 63, 2e-3
HELD_PROJECT = "garden"


def _field(name: str) -> str:
    return name if name in FIELDS else "datafield"


def _collection(name: str) -> str:
    return "data" if Q.is_data(name) else name


def message(text: str, world_: dict) -> list:
    """A message as tokens: a word that says a value is its field
    (`<kind>`), a word that names a field is that (`f:raise`), any other is
    itself."""
    stands: dict = {}
    for name, rows in world_.items():
        for field in {key for row in rows[:1] for key in row}:
            if Q.says(text, field):
                stands.setdefault(Q.said_as(text, field), f"f:{_field(field)}")
            value = Q.said_value(text, rows, field)
            if value is not None:
                for word in (Q.said_as(text, value) or "").split():
                    stands.setdefault(word, f"<{_field(field)}>")
    return [stands.get(word.lower(), word.lower())
            for word in Q._words(text) if word]


def _steps(steps: list, inner: str = "") -> list:
    out = []
    for step in steps:
        if step[0] in ("is", "has"):
            out.append(f"{inner}{step[0]}:{_field(step[1])}")
        else:
            out += [f"{step[0]}:{_collection(step[1])}",
                    f"mine:{_field(step[2])}", f"theirs:{_field(step[3])}"]
            out += _steps(step[4], "in-")
    return out


def candidate(way: dict, bound: dict) -> list:
    """A candidate as tokens of the query language."""
    give = bound["give"]
    return [f"from:{_collection(way['from'])}"] + _steps(way["steps"]) + \
        [f"give:{give[0]}"] + ([f"gives:{_field(give[1])}"]
                               if len(give) > 1 else [])


def numbers(way: dict, bound: dict, library: dict, cells_: dict) -> list:
    """What is counted of a candidate: its feelings' cell (three numbers,
    and towards each of the six), how much of the message it says, how long
    it is."""
    cell = feeling.mood([cells_[about] for about in
                         feeling.parts_of(way, library)[1:]
                         if about in cells_])
    return [*cell, *(feeling.towards(cell, name) for name in
                     feeling.FEELINGS),
            bound["said"], synth.size(way, library), len(way["steps"])]


# ---------------------------------------------------------------- the data

def data(projects=curriculum.PROJECTS) -> list:
    """Its own questions, every candidate run: [{text, fixture, way, said,
    candidates: [[tokens, numbers, right]]}], candidates in the search's
    own order."""
    found = ways.load()
    cells_ = feeling.cells()
    out = []
    for one in curriculum.questions(found, projects):
        world_ = Q.world(curriculum._held(one["fixture"]))
        text = one["turns"][0]
        rows_ = []
        for way, bound in synth.candidates(world_, text, found["library"]):
            rows, value = Q.run(bound, world_)
            right = not Q.empty(bound, value) and curriculum.right(
                one, Q.said(bound, rows, value))
            rows_.append([candidate(way, bound),
                          numbers(way, bound, found["library"], cells_),
                          bool(right)])
        if any(row[2] for row in rows_):
            out.append({"text": text, "fixture": one["fixture"],
                        "way": one["way"], "said": message(text, world_),
                        "candidates": rows_})
    return out


def load() -> list:
    if not DATA.exists():
        raise SystemExit("no data yet: python -m research.v706.proposer data")
    return json.loads(DATA.read_text(encoding="utf-8"))


# --------------------------------------------------------------- the model

def _net(words: int):
    import torch
    from torch import nn

    class Net(nn.Module):
        def __init__(self):
            super().__init__()
            self.word = nn.Embedding(words, WIDTH, padding_idx=0)
            self.side = nn.Embedding(2, WIDTH)
            self.place = nn.Embedding(LONGEST, WIDTH)
            self.felt = nn.Linear(9, WIDTH)
            self.counted = nn.Linear(3, WIDTH)
            layer = nn.TransformerEncoderLayer(
                WIDTH, HEADS, 2 * WIDTH, dropout=0.1, batch_first=True,
                norm_first=True)
            self.read = nn.TransformerEncoder(layer, LAYERS,
                                              enable_nested_tensor=False)
            self.say = nn.Linear(WIDTH, 1)

        def forward(self, tokens, sides, counts):
            at = torch.arange(tokens.shape[1], device=tokens.device)
            x = self.word(tokens) + self.side(sides) + self.place(at)[None]
            first = self.felt(counts[:, :9] / 4) + \
                self.counted(counts[:, 9:] / 4)
            x = torch.cat([x[:, :1] + first[:, None], x[:, 1:]], 1)
            x = self.read(x, src_key_padding_mask=tokens == 0)
            return self.say(x[:, 0]).squeeze(-1)
    return Net()


class Proposer:
    """The taught net, and the words it knows."""

    def __init__(self, words: dict, net=None):
        import torch
        self.torch = torch
        self.words = words
        self.device = "cuda" if torch.cuda.is_available() else "cpu"
        self.net = (net or _net(len(words))).to(self.device)

    def _rows(self, said: list, candidates: list):
        torch = self.torch
        unknown = self.words["<unk>"]
        head = [self.words["<cls>"]] + [self.words.get(word, unknown)
                                        for word in said][:LONGEST // 2]
        tokens, sides = [], []
        for one in candidates:
            tail = [self.words.get(token, unknown) for token in one[0]]
            row = (head + [self.words["<sep>"]] + tail)[:LONGEST]
            side = ([0] * (len(head) + 1) + [1] * len(tail))[:LONGEST]
            tokens.append(row + [0] * (LONGEST - len(row)))
            sides.append(side + [0] * (LONGEST - len(side)))
        return (torch.tensor(tokens, device=self.device),
                torch.tensor(sides, device=self.device),
                torch.tensor([one[1] for one in candidates],
                             dtype=torch.float32, device=self.device))

    def scores(self, said: list, candidates: list) -> list:
        """How likely each candidate is to be right: higher first."""
        torch = self.torch
        self.net.eval()
        out = []
        with torch.no_grad():
            for start in range(0, len(candidates), 2048):
                out += self.net(*self._rows(
                    said, candidates[start:start + 2048])).tolist()
        return out

    def order(self, world_: dict, text: str, library: dict, cells_: dict):
        """For `synth.candidates`: [(way, bound)] -> a score each."""
        said = message(text, world_)

        def scored(fit: list) -> list:
            return self.scores(said, [
                [candidate(way, bound),
                 numbers(way, bound, library, cells_)]
                for way, bound in fit])
        return scored

    def save(self, folder: Path = OUT) -> None:
        folder.mkdir(parents=True, exist_ok=True)
        self.torch.save(self.net.state_dict(), folder / "net.pt")
        (folder / "words.json").write_text(
            json.dumps(self.words, ensure_ascii=False), encoding="utf-8")

    @classmethod
    def kept(cls, folder: Path = OUT):
        """The proposer on disk; None where none was taught."""
        if not (folder / "net.pt").exists():
            return None
        import torch
        words = json.loads((folder / "words.json").read_text(
            encoding="utf-8"))
        one = cls(words)
        one.net.load_state_dict(torch.load(folder / "net.pt",
                                           map_location=one.device))
        return one


def taught(questions: list, seed: int = 706, epochs: int = EPOCHS):
    """A proposer taught these questions: of each, a right candidate told
    from `AGAINST` that are not."""
    import torch
    torch.manual_seed(seed)
    chance = random.Random(seed)
    words = {"<pad>": 0, "<cls>": 1, "<sep>": 2, "<unk>": 3}
    for one in questions:
        for token in one["said"]:
            words.setdefault(token, len(words))
        for row in one["candidates"]:
            for token in row[0]:
                words.setdefault(token, len(words))
    proposer = Proposer(words)
    net = proposer.net
    best = torch.optim.AdamW(net.parameters(), lr=RATE, weight_decay=0.01)
    split = [([row for row in one["candidates"] if row[2]],
              [row for row in one["candidates"] if not row[2]], one["said"])
             for one in questions]
    for _ in range(epochs):
        net.train()
        chance.shuffle(split)
        for right, wrong, said in split:
            if not wrong:
                continue
            rows = [chance.choice(right)] + chance.sample(
                wrong, min(AGAINST, len(wrong)))
            # a word it has not met is one it must do without
            heard = [word if chance.random() > 0.05 else "<unk>"
                     for word in said]
            scores = net(*proposer._rows(heard, rows))
            loss = torch.nn.functional.cross_entropy(
                scores[None], torch.zeros(1, dtype=torch.long,
                                          device=proposer.device))
            best.zero_grad()
            loss.backward()
            best.step()
    return proposer


# ------------------------------------------------------------- measuring

def _place(scores: list, candidates: list) -> int:
    """Where the first right candidate comes, tried highest score first
    (the search's own order where two are alike)."""
    order = sorted(range(len(candidates)), key=lambda at: (-scores[at], at))
    return next(place for place, at in enumerate(order, 1)
                if candidates[at][2])


def _summed(places: list) -> dict:
    places = sorted(places)
    if not places:
        return {}
    return {"questions": len(places),
            "first try": sum(one == 1 for one in places),
            "within 5": sum(one <= 5 for one in places),
            "median": places[len(places) // 2],
            "mean": round(sum(places) / len(places), 1)}


def compared(proposer, held: list) -> dict:
    own, its = [], []
    for one in held:
        candidates = one["candidates"]
        own.append(next(place for place, row in enumerate(candidates, 1)
                        if row[2]))
        its.append(_place(proposer.scores(one["said"], candidates),
                          candidates))
    return {"the search's own order": _summed(own),
            "the proposer's": _summed(its)}


def measure() -> dict:
    questions = load()
    out = {"questions": len(questions)}
    start = time.time()
    train = [one for one in questions if one["fixture"] != HELD_PROJECT]
    held = [one for one in questions if one["fixture"] == HELD_PROJECT]
    out[f"held out: the project {HELD_PROJECT}"] = compared(taught(train),
                                                            held)
    found = ways.load()
    by_way = {}
    for way in sorted({one["way"] for one in questions}):
        train = [one for one in questions if one["way"] != way]
        held = [one for one in questions if one["way"] == way]
        by_way[found["ways"][way].get("learnt from", str(way))] = compared(
            taught(train), held)
    out["held out: a way's questions, each in turn"] = by_way
    own = [place for one in by_way.values() for place in
           [one["the search's own order"]]]
    its = [one["the proposer's"] for one in by_way.values()]
    out["all ways held out in turn, together"] = {
        "questions": sum(one["questions"] for one in its),
        "first try: the search's own order": sum(
            one["first try"] for one in own),
        "first try: the proposer's": sum(one["first try"] for one in its),
        "within 5: the search's own order": sum(
            one["within 5"] for one in own),
        "within 5: the proposer's": sum(one["within 5"] for one in its)}
    out["seconds"] = round(time.time() - start)
    return out


def main(argv=None) -> int:
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument("job", choices=("data", "measure", "train"))
    options = parser.parse_args(argv)
    if options.job == "data":
        start = time.time()
        found = data()
        DATA.parent.mkdir(exist_ok=True)
        DATA.write_text(json.dumps(found), encoding="utf-8")
        print(f"{len(found)} questions, "
              f"{sum(len(one['candidates']) for one in found)} candidates, "
              f"{sum(row[2] for one in found for row in one['candidates'])} "
              f"right, {round(time.time() - start)}s -> {DATA}")
    elif options.job == "measure":
        print(json.dumps(measure(), indent=1, ensure_ascii=False))
    else:
        proposer = taught(load())
        proposer.save()
        print(f"taught on {len(load())} questions -> {OUT}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
