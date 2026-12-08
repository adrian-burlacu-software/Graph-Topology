"""The kernel (v707): a learner of answers, whose own workings are data, and
everything it could ever try worked out once on the card.

A **case** is a message said of a project, and a check of the answer. An
answer is a small query: conditions on one collection of the project's
records, and what to give of the records that pass. A **way** is the shape
of a query that answered a case, kept to answer the messages that say as
much.

**The learner is data** (`LEARNER`): which kinds of condition there are,
which kinds of giving, what order candidates are tried in, how much of a
message a way must use to speak, how like the message it was learnt from
another must be. Nothing in this file decides those: `rsi` changes them and
keeps what makes the learner learn better.

**Everything once** (`Cache`): for every case, every query that every
learner there could be might try is built, run and checked -- the conditions
as masks over the records and the queries as one product of them, on the
GPU. What is kept is a row a query: its case, its shape, what kinds it is
made of, how much it says, whether it answers, whether it is right. After
that a learner is a filter and an order over those rows, and to judge one
(`Cache.judge`: learn from some cases, answer the others) is a few
operations over all of them at once -- so hundreds of learners can be
judged in the time one round of the old loop took.
"""
from __future__ import annotations

import itertools
import re
from pathlib import Path

import torch

from research.v707 import world

DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
FIXTURES = Path(__file__).resolve().parents[1] / "v704" / "fixtures"

#: every kind of condition a learner may have, and of giving
CONDS = ("eq", "set", "link", "unlink", "ne", "lt", "gt", "num", "max",
         "min", "whole", "missing")
#: kinds of condition it has only once it has composed them (`Cache`'s
#: `composed`): what a word of a message may stand for, put with what is
#: done with it, in ways the kinds it starts with do not --
#:   whole     the message names a collection itself (`how many members`)
#:   missing   the message writes a name that nothing in the project has
COMPOSED = ("whole", "missing")
GIVES = ("list", "count", "any", "pick", "sum", "top", "least", "mean")
#: kinds of answer that are not a query of the project's records: the
#: pieces of the old system, each put on alone (`pieces`, roadmap 2). A
#: learner has one only where the cache was built with it and the loop took
#: it up
PIECES = ("run", "none", "ask", "edit", "recall", "calc", "fact", "write")
GIVES = GIVES + PIECES
ORDERS = ("said", "size", "left", "links")

#: the learner it starts as: what v706's search was
LEARNER = {"conds": ["eq", "set", "link", "unlink"],
           "gives": ["list", "count", "any", "pick"],
           "order": ["said", "size"],
           "most": 3,           # conditions a way has at most
           "left": 0,           # said words of its collection it may not use
           "alike": 0.0,        # how like its own message another must be
           "empty": "silent",   # a way that finds nothing: silent, or the
                                # next way is asked
           "words": "off",      # ways told apart by the words of the
                                # messages they were right and wrong for:
                                # off; on, each word counted for and
                                # against; near, by the message most like it
           "smooth": 1.0,       # ... how much one message counts
           "sure": 0.0,         # ... how much the words must say to speak
           "weigh": "even",     # ... every word alike, or the rare ones more
           "doubt": 0.0}        # ... how much surer a way must be that
                                # would have been wrong of a case it was
                                # taught, had it not been taught it

MOST, ATOMS, LINKS, SHARED, BASE = 3, 14, 10, 0.3, 4096
#: how alike the encoder finds two messages that have nothing to do with
#: each other
READ_FLOOR = 0.3
BIG = 1 << 62


# ------------------------------------------------------------ what is said

def _words(text: str) -> list:
    return [one.strip(".,?!'\"`()") for one in text.split()]


def said_as(words: list, value) -> str | None:
    """The word of a message that says a value: itself, more than one of it
    (`classes`), a path by its last part; a word with capitals inside the
    sentence only as it is written."""
    if not isinstance(value, str) or len(value) < 2:
        return None
    lower = value.lower()
    if " " in lower:
        return lower if lower in " ".join(words).lower() else None
    for at, word in enumerate(words):
        if word == value:
            return word.lower()
        if at and word != word.lower():
            continue
        word = word.lower()
        if word == lower:
            return word
        if len(lower) >= 3 and word.startswith(lower) and \
                word[len(lower):] in ("s", "es"):
            return word
        if "/" in lower and lower.rpartition("/")[2] == word:
            return word
    return None


def _said_number(words: list) -> list:
    out = []
    for word in words:
        if re.fullmatch(r"-?\d+(\.\d+)?", word):
            out.append((word, float(word)))
    return out


# -------------------------------------------------------------- a project

class Table:
    """A collection on the card: a column of ids a text field (-1 where it
    has none), of numbers a number field (nan)."""

    def __init__(self, name: str, rows: list):
        self.name, self.rows = name, rows
        self.kind = "data" if ":" in name else name
        fields: dict = {}
        for row in rows:
            for key, value in row.items():
                fields.setdefault(key, []).append(value)
        self.fields = list(fields)
        self.numeric = [key for key, some in fields.items()
                        if all(isinstance(one, (int, float)) for one in some)]
        self.textual = [key for key in fields if key not in self.numeric]
        self.values = {key: sorted({str(row[key]) for row in rows
                                    if row.get(key) not in (None, "")})
                       for key in self.textual}
        self.text = {}
        for key in self.textual:
            at = {value: place for place, value in
                  enumerate(self.values[key])}
            self.text[key] = torch.tensor(
                [at.get(str(row.get(key)), -1)
                 if row.get(key) not in (None, "") else -1 for row in rows],
                device=DEVICE)
        self.number = {key: torch.tensor(
            [float(row[key]) if key in row else float("nan")
             for row in rows], device=DEVICE) for key in self.numeric}

    def token(self, field: str, named: bool = False) -> str:
        """A field as a way names it: by name in the collections every
        project has; in a project's own data by what it is, so that a way
        learnt of one project's data answers of another's -- the field its
        records are named by, another text, a number, and a number the
        message names (`number*`: `the average fee`)."""
        if self.kind != "data":
            return field
        if field in self.numeric:
            return "number*" if named else "number"
        naming = "name" if "name" in self.textual else self.textual[0]
        return "name" if field == naming else "text"


_PROJECTS: dict = {}


def root_of(fixture: str) -> Path:
    own = Path(__file__).with_name("fixtures") / fixture
    return own if own.exists() else FIXTURES / fixture


def project(fixture: str) -> dict:
    if fixture not in _PROJECTS:
        _PROJECTS[fixture] = {
            name: Table(name, rows) for name, rows in
            world.read(root_of(fixture)).items() if rows}
    return _PROJECTS[fixture]


# ---------------------------------------------------------- the candidates

class Atom:
    __slots__ = ("kind", "token", "mask", "words", "field", "post", "said")

    def __init__(self, kind, token, mask, word, field, post=None):
        self.kind, self.token, self.mask = kind, token, mask
        self.words = tuple(one for one in (
            word if isinstance(word, tuple) else (word,)) if one)
        self.field, self.post = field, post
        self.said = bool(self.words)


def _called(table: Table) -> list:
    """What a collection itself may be called by."""
    if table.kind != "data":
        return [table.name]
    path, _, place = table.name.rpartition(":")
    base = path.rpartition("/")[2]
    stem = base.rpartition(".")[0]
    return [base, stem, stem.rstrip("s"), place, place.rstrip("s")]


def _atoms(table: Table, words: list, numbers: list,
           composed: tuple = ()) -> list:
    """The conditions on a collection that a message could mean."""
    out = []
    rows = len(table.rows)
    if "whole" in composed:
        word = next((said for said in (said_as(words, one)
                                       for one in _called(table)) if said),
                    None)
        if word:
            out.append(Atom("whole", "whole", torch.ones(
                rows, dtype=torch.bool, device=DEVICE), word, None))
    for field in table.textual:
        said = [(said_as(words, value), value)
                for value in table.values[field]]
        said = [(word, value) for word, value in said if word]
        if said:
            written = set(words)
            word, value = max(said, key=lambda one: (
                one[1] in written, len(one[1]), one[1]))
            ids = table.text[field]
            hit = ids == table.values[field].index(value)
            out.append(Atom("eq", f"eq:{table.token(field)}", hit, word,
                            field))
            out.append(Atom("ne", f"ne:{table.token(field)}",
                            ~hit & (ids >= 0), word, field))
    for field in table.fields:
        word = said_as(words, field)
        if word:
            column = table.text.get(field)
            there = column >= 0 if column is not None else \
                ~torch.isnan(table.number[field])
            out.append(Atom("set", f"set:{table.token(field)}", there, word,
                            field))
    for field in table.numeric:
        column = table.number[field]
        named = said_as(words, field)
        token = table.token(field, bool(named))
        for word, number in numbers:
            for kind, hit in (("lt", column < number), ("gt", column > number),
                              ("num", column == number)):
                out.append(Atom(kind, f"{kind}:{token}", hit, (word, named),
                                field))
        full = torch.ones(rows, dtype=torch.bool, device=DEVICE)
        out.append(Atom("max", f"max:{token}", full, named, field,
                        post=("max", column)))
        out.append(Atom("min", f"min:{token}", full, named, field,
                        post=("min", column)))
    return out


def _links(table: Table, tables: dict, atoms: dict) -> list:
    out = []
    for other in tables.values():
        if other is table or len(out) >= LINKS:
            continue
        inner = [one for one in atoms[other.name]
                 if one.kind in ("eq", "set")]
        if not inner:
            continue
        for mine in table.textual:
            own = set(table.values[mine])
            for theirs in other.textual:
                values = set(other.values[theirs])
                shared = len(own & values)
                if not shared or shared < SHARED * min(len(own), len(values)):
                    continue
                at = {value: place for place, value in
                      enumerate(table.values[mine])}
                for one in inner:
                    if one.kind == "eq" and one.field == theirs:
                        continue
                    reached = {other.values[theirs][place] for place in
                               other.text[theirs][one.mask].tolist()
                               if place >= 0}
                    places = torch.tensor(
                        [at[value] for value in reached if value in at] or
                        [-2], device=DEVICE)
                    column = table.text[mine]
                    hit = torch.isin(column, places)
                    token = (f"{other.kind}:{table.token(mine)}:"
                             f"{other.token(theirs)}:{one.token}")
                    out.append(Atom("link", f"link:{token}", hit, one.words,
                                    mine))
                    out.append(Atom("unlink", f"unlink:{token}",
                                    ~hit & (column >= 0), one.words, mine))
    return out[:LINKS]


def _number(value: float) -> str:
    return str(int(value)) if float(value).is_integer() else \
        str(round(value, 2))


def _answer(kind: str, field, rows: list):
    """(what is said, whether anything is)."""
    if kind == "count":
        return str(len(rows)), bool(rows)
    if kind == "any":
        # only yes or no: what there is, is for a list to say
        return ("Yes." if rows else "No."), True
    values = [row[field] for row in rows if row.get(field) not in (None, "")]
    if kind in ("list", "pick"):
        seen = list(dict.fromkeys(str(one) if not isinstance(one, float)
                                  else _number(one) for one in values))
        return ", ".join(seen[:30]), bool(seen)
    if not values:
        return "", False
    return _number({"sum": sum, "top": max, "least": min,
                    "mean": lambda some: sum(some) / len(some)}[kind](
                        values)), True


class Cache:
    """Every query every learner might try, of every case: a row each."""

    COLUMNS = ("case", "shape", "conds", "give", "count", "said", "left",
               "links", "there", "right", "place")

    def __init__(self, cases: list, composed: tuple = (),
                 pieces: tuple = (), texts: bool = False):
        self.cases, self.composed = cases, tuple(composed)
        #: with `texts`: what each right row says, by (case, place)
        self.texts: dict | None = {} if texts else None
        self.pieces = tuple(pieces)
        self.tokens: dict = {"": 0}
        self.blank: dict = {}
        parts = {name: [] for name in self.COLUMNS}
        others = []
        if "write" in self.pieces:
            from research.v707 import pieces as P
            P.prewrite(cases)
        for at, case in enumerate(cases):
            others.append(self._case(at, case, parts))
        self.rows = {name: torch.cat(some) if some else
                     torch.zeros(0, dtype=torch.long, device=DEVICE)
                     for name, some in parts.items()}
        self.size = len(self.rows["case"])
        if self.pieces:
            from research.v707 import pieces as P
            P.keep_runs()
        # the words of each case's message that say nothing of the
        # project, a column a word: what ways are told apart by
        self.words: dict = {}
        for one in others:
            for word in sorted(one):
                self.words.setdefault(word, len(self.words))
        bag = torch.zeros((len(cases), max(1, len(self.words))),
                          device=DEVICE)
        for at, one in enumerate(others):
            if one:
                bag[at, [self.words[word] for word in one]] = 1.0
        self.bag = bag
        # how alike two cases' messages are, in those words
        both = bag @ bag.T
        either = bag.sum(1)[:, None] + bag.sum(1)[None, :] - both
        self.alike = torch.where(either > 0, both / either.clamp(min=1),
                                 torch.ones_like(both))
        # ... and with a word counting the more, the fewer messages say it
        rare = torch.log((len(cases) + 1.0) / (bag.sum(0) + 1.0))
        both = (bag * rare) @ bag.T
        heavy = (bag * rare).sum(1)
        either = heavy[:, None] + heavy[None, :] - both
        self.alike_rare = torch.where(
            either > 0, both / either.clamp(min=1e-6), torch.ones_like(both))

    def read_alike(self, floor: float = READ_FLOOR):
        """How alike two messages are to a small encoder taught to read
        sentences (MiniLM, `llm/MiniLM-L6-v2`), each read with what it says
        of its project left blank: words that mean the same count as the
        same (`plus`, `added to`). Its likeness is stretched so that two
        unrelated messages are at nought. A setting the loop may choose
        (`weigh`: read, or both -- the greater of it and shared words)."""
        if getattr(self, "_read", None) is None:
            from transformers import AutoModel, AutoTokenizer
            path = Path(__file__).resolve().parents[2] / "llm" /                 "MiniLM-L6-v2"
            reader = AutoTokenizer.from_pretrained(path)
            model = AutoModel.from_pretrained(path).to(DEVICE).eval()
            texts = [self.blank[at] for at in range(len(self.cases))]
            out = []
            with torch.no_grad():
                for at in range(0, len(texts), 64):
                    batch = reader(texts[at:at + 64], padding=True,
                                   truncation=True, max_length=128,
                                   return_tensors="pt").to(DEVICE)
                    hidden = model(**batch).last_hidden_state
                    mask = batch["attention_mask"][:, :, None].float()
                    out.append((hidden * mask).sum(1) / mask.sum(1))
            vectors = torch.nn.functional.normalize(torch.cat(out), dim=1)
            self._read = vectors @ vectors.T
        return ((self._read - floor) / (1.0 - floor)).clamp(min=0.0)

    def _token(self, token: str) -> int:
        if token not in self.tokens:
            self.tokens[token] = len(self.tokens)
            assert len(self.tokens) < BASE
        return self.tokens[token]

    def _case(self, at: int, case, parts: dict) -> set:
        tables = dict(project(case.fixture))
        text = case.turns[-1]
        words = _words(text)
        numbers = _said_number(words)
        if len(case.turns) > 1:
            before = set(case.turns[-2].replace("?", " ").split())
            last = [row for row in tables["symbols"].rows
                    if row["name"] in before]
            if last:
                tables["last"] = Table("last", last)
        atoms = {name: _atoms(table, words, numbers, self.composed)
                 for name, table in tables.items()}
        if "missing" in self.composed and "symbols" in tables:
            said = {word for own in atoms.values() for one in own
                    for word in one.words}
            none = torch.zeros(len(tables["symbols"].rows), dtype=torch.bool,
                               device=DEVICE)
            for place_, word in enumerate(words):
                if re.fullmatch(r"[A-Za-z_][A-Za-z0-9_]*", word) and (
                        "_" in word or (place_ and word != word.lower())) \
                        and word.lower() not in said:
                    atoms["symbols"].append(Atom(
                        "missing", "missing:name", none, word.lower(),
                        "name"))
        said_words = set()
        place = 0
        check: dict = {}

        def right(answer: str) -> bool:
            if answer not in check:
                if getattr(case.check, "changes", False):
                    check[answer] = False
                else:
                    try:
                        check[answer] = bool(case.check(
                            {"reply": {"text": answer}}, None))
                    except Exception:               # noqa: BLE001
                        check[answer] = False
            return check[answer]

        for name, table in tables.items():
            own = atoms[name]
            said_words |= {word for one in own for word in one.words}
            if not any(one.said for one in own) and name != "last":
                continue
            some = sorted(own, key=lambda one: not one.said)[:ATOMS] + \
                _links(table, tables, atoms)
            place = self._collection(at, table, some, words, right, parts,
                                     place)
        if self.pieces:
            # what the pieces could answer: a row each, of no conditions
            from research.v707 import pieces as P
            found, used = P.candidates(case, tables, words, self.pieces)
            said_words |= used
            if found:
                long = lambda some: torch.tensor(  # noqa: E731
                    some, device=DEVICE)
                size = len(found)
                good = [P.judged(case, turn, edit)
                        for _, _, _, turn, edit in found]
                zero = torch.zeros(size, dtype=torch.long, device=DEVICE)
                columns = {
                    "case": zero + at,
                    "shape": long([self._token(f"piece:{token}")
                                   for _, token, _, _, _ in found]),
                    "conds": zero, "count": zero, "left": zero,
                    "links": zero,
                    "give": long([GIVES.index(kind)
                                  for kind, _, _, _, _ in found]),
                    "said": long([min(31, said)
                                  for _, _, said, _, _ in found]),
                    "there": torch.ones(size, dtype=torch.bool,
                                        device=DEVICE),
                    "right": long(good).bool(),
                    "place": place + torch.arange(size, device=DEVICE)}
                for name, some in columns.items():
                    parts[name].append(some)
                if self.texts is not None:
                    for more, (one, fine) in enumerate(zip(found, good)):
                        if fine:
                            self.texts[(at, place + more)] =                                 one[3]["reply"]["text"]
                place += size
        for table in tables.values():
            said_words |= {said_as(words, field) for field in table.fields}
        # the message with what it says of its project left blank: what an
        # encoder reads it as (`read_alike`)
        self.blank[at] = " ".join(
            "it" if word.lower() in said_words or
            re.fullmatch(r"-?\d+(\.\d+)?", word) else word
            for word in words if word)
        return {word.lower() for word in words
                if word and word.lower() not in said_words and
                not re.fullmatch(r"-?\d+(\.\d+)?", word)}

    def _collection(self, at, table, atoms, words, right, parts, place):
        count = len(atoms)
        # the words a message says of this collection, a bit each
        bits: dict = {}
        for one in atoms:
            if one.kind not in ("link", "unlink"):
                for word in one.words:
                    bits.setdefault(word, 1 << len(bits))
        named = {field: said_as(words, field) for field in table.fields}
        for word in named.values():
            if word:
                bits.setdefault(word, 1 << len(bits))
        whole = sum(bits.values())
        chosen = []
        for size in range(0, MOST + 1):
            for some in itertools.combinations(range(count), size):
                picked = [atoms[one] for one in some]
                if sum(one.kind in ("link", "unlink") for one in picked) > 1 \
                        or sum(one.post is not None for one in picked) > 1:
                    continue
                same = [one.field for one in picked
                        if one.kind in ("eq", "ne")]
                if len(set(same)) < len(same):
                    continue
                if not any(one.said for one in picked) and \
                        table.name != "last":
                    continue
                chosen.append(some)
        if not chosen:
            return place
        # every chosen set of conditions as a mask over the records, in one
        # product: a record passes where no chosen condition fails it
        plain = torch.stack([one.mask for one in atoms]).float()
        pick = torch.zeros((len(chosen), count), device=DEVICE)
        for row, some in enumerate(chosen):
            if some:
                pick[row, list(some)] = 1.0
        passes = (pick @ (1.0 - plain)) == 0
        for row, some in enumerate(chosen):
            for one in some:
                post = atoms[one].post
                if post is not None:
                    column = post[1]
                    held = passes[row] & ~torch.isnan(column)
                    if held.any():
                        best = column[held].max() if post[0] == "max" \
                            else column[held].min()
                        passes[row] = held & (column == best)
                    else:
                        passes[row] = held
        unique, which = torch.unique(passes, dim=0, return_inverse=True)
        which = which.tolist()
        kept = [mask.nonzero().flatten().tolist() for mask in unique]
        # what may be given
        gives = [("count", None, None), ("any", None, None)]
        for field in table.fields:
            gives.append(("list", field, None))
            if named[field]:
                gives.append(("pick", field, named[field]))
        for field in table.numeric:
            for kind in ("sum", "top", "least", "mean"):
                gives.append((kind, field, named[field]))
        there = torch.zeros((len(kept), len(gives)), dtype=torch.bool)
        good = torch.zeros((len(kept), len(gives)), dtype=torch.bool)
        spoken: dict = {}
        for mask in set(which):
            records = [table.rows[one] for one in kept[mask]]
            for give, (kind, field, _) in enumerate(gives):
                said, any_ = _answer(kind, field, records)
                there[mask, give] = any_
                good[mask, give] = any_ and right(said)
                if self.texts is not None and good[mask, give]:
                    spoken[(mask, give)] = said
        # of each chosen set of conditions, and of each giving, what counts
        at_field = {field: 1 << place
                    for place, field in enumerate(table.fields)}
        tokens, conds, counts, own, links, more, used = \
            [], [], [], [], [], [], []
        for some in chosen:
            picked = [atoms[one] for one in some]
            row = sorted(self._token(one.token) for one in picked)
            tokens.append(row + [0] * (MOST - len(row)))
            conds.append(sum({1 << CONDS.index(one.kind)
                              for one in picked}))
            counts.append(len(picked))
            own.append(sum({bits[word] for one in picked
                            if one.kind not in ("link", "unlink")
                            for word in one.words}))
            links.append(sum(one.kind in ("link", "unlink")
                             for one in picked))
            more.append(len({word for one in picked
                             if one.kind in ("link", "unlink")
                             for word in one.words if word not in bits}))
            used.append(sum({at_field.get(one.field, 0)
                             for one in picked}))
        long = lambda some: torch.tensor(some, device=DEVICE)  # noqa: E731
        tokens, conds, counts, own, links, more, used = map(
            long, (tokens, conds, counts, own, links, more, used))
        give_token = long([self._token(
            f"give:{kind}" + (f":{table.token(field, bool(word))}"
                              if field else ""))
            for kind, field, word in gives])
        give_kind = long([GIVES.index(kind) for kind, _, _ in gives])
        give_word = long([bits[word] if word else 0 for _, _, word in gives])
        give_field = long([at_field[field] if field and kind in
                           ("list", "pick") else 0
                           for kind, field, _ in gives])
        shape = torch.full((len(chosen),), self._token(f"from:{table.kind}"),
                           device=DEVICE)
        for place_ in range(MOST):
            shape = shape * BASE + tokens[:, place_]
        shape = shape[:, None] * BASE + give_token[None, :]
        mine = own[:, None] | give_word[None, :]

        def ones(some):
            out = torch.zeros_like(some)
            for bit in range(max(1, len(bits))):
                out += (some >> bit) & 1
            return out
        valid = (used[:, None] & give_field[None, :]) == 0
        which_ = long(which)
        wide = lambda some: some[:, None].expand(-1, len(gives))  # noqa: E731
        columns = {
            "case": torch.full_like(shape, at), "shape": shape,
            "conds": wide(conds), "give": give_kind[None, :].expand(
                len(chosen), -1),
            "count": wide(counts),
            "said": (ones(mine) + more[:, None]).clamp(max=31),
            "left": ones(whole & ~mine).clamp(max=31),
            "links": wide(links),
            "there": there.to(DEVICE)[which_], "right": good.to(DEVICE)[which_]}
        size = int(valid.sum())
        if spoken:
            for more, (row, give) in enumerate(valid.nonzero().tolist()):
                said = spoken.get((which[row], give))
                if said is not None:
                    self.texts[(at, place + more)] = said
        for name, some in columns.items():
            parts[name].append(some[valid])
        parts["place"].append(place + torch.arange(size, device=DEVICE))
        return place + size

    # ----------------------------------------------------- judging a learner

    def _allowed(self, learner: dict):
        rows = self.rows
        conds = 0
        for kind in learner["conds"]:
            conds |= 1 << CONDS.index(kind)
        gives = torch.zeros(len(GIVES), dtype=torch.bool, device=DEVICE)
        for kind in learner["gives"]:
            gives[GIVES.index(kind)] = True
        return ((rows["conds"] & ~conds) == 0) & gives[rows["give"]] & \
            (rows["count"] <= learner["most"])

    def _key(self, learner: dict):
        rows = self.rows
        key = torch.zeros(self.size, dtype=torch.long, device=DEVICE)
        for feature in learner["order"]:
            value = 31 - rows["said"] if feature == "said" else \
                rows["count"] if feature == "size" else rows[feature]
            key = key * 32 + value.clamp(0, 31)
        return key * (1 << 24) + rows["place"]

    def _first(self, key, mask):
        """Of each case, its row of the lowest key among those in `mask`:
        (the row's place among all rows, or -1)."""
        cases = len(self.cases)
        best = torch.full((cases,), BIG, device=DEVICE).scatter_reduce(
            0, self.rows["case"][mask], key[mask], "amin")
        first = torch.full((cases,), -1, dtype=torch.long, device=DEVICE)
        hit = mask & (key == best[self.rows["case"]])
        first[self.rows["case"][hit]] = hit.nonzero().flatten()
        return first, best

    def learn(self, learner: dict, train):
        """The ways a learner learns from some cases: of each, the shape of
        the first right query in its order. (shapes, the case each is from,
        how many queries were tried)."""
        allowed, key = self._allowed(learner), self._key(learner)
        taught = train[self.rows["case"]]
        first, best = self._first(
            key, allowed & taught & self.rows["right"] & self.rows["there"])
        found = first >= 0
        tried = (allowed & taught & (key < best[self.rows["case"]])).sum() \
            + found.sum()
        return self.rows["shape"][first[found]], \
            found.nonzero().flatten(), int(tried)

    def _could(self, learner: dict, shapes, cases):
        """The rows by which a learnt shape could speak to some cases."""
        rows = self.rows
        could = self._allowed(learner) & cases[rows["case"]] & \
            (rows["left"] <= learner["left"]) & torch.isin(rows["shape"],
                                                           shapes)
        if learner.get("empty") == "next":
            could &= rows["there"]
        return could

    def evidence(self, learner: dict, shapes, train):
        """What the words of a message say for each way: over the cases it
        was taught, the words of those a way would have answered right
        against the words of those it would have answered wrong. (the ways'
        shapes in order, a score a case and way.)"""
        rows = self.rows
        ways = torch.unique(shapes)
        cases = len(self.cases)
        could = self._could(learner, ways, train).nonzero().flatten()
        pair = rows["case"][could] * len(ways) + torch.searchsorted(
            ways, rows["shape"][could])
        size = cases * len(ways)
        right = torch.zeros(size, device=DEVICE).scatter_reduce(
            0, pair, (rows["right"] & rows["there"])[could].float(), "amax")
        there = torch.zeros(size, device=DEVICE).scatter_reduce(
            0, pair, rows["there"][could].float(), "amax")
        right = right.view(cases, len(ways))
        wrong = there.view(cases, len(ways)) - right
        smooth = learner.get("smooth", 1.0)
        if learner.get("words") == "near":
            # the message most like this one that a way was right for,
            # against the one most like it that it was wrong for
            weigh = learner.get("weigh")
            # `both`: the greater of shared words and the encoder's
            # likeness; `close`, `closer`: the same, the encoder counting
            # only for messages it reads as nearly the same
            floor = {"both": READ_FLOOR, "close": 0.5, "closer": 0.7}
            like = (self.alike_rare if weigh == "rare"
                    else self.read_alike() if weigh == "read"
                    else torch.maximum(self.alike_rare,
                                       self.read_alike(floor[weigh]))
                    if weigh in floor else self.alike)[:, :, None]
            score = (like * right[None]).amax(1) -                 (like * wrong[None]).amax(1)
            doubt = learner.get("doubt", 0.0)
            if doubt:
                # doubt: each case it was taught, asked as if it had not
                # been (the most like it among the others) -- a way that
                # would then have spoken wrongly is doubted, by how often,
                # and must be that much surer to speak
                others = like * (1.0 - torch.eye(
                    cases, device=DEVICE))[:, :, None]
                alone = (others * right[None]).amax(1) -                     (others * wrong[None]).amax(1)
                spoke = alone >= learner.get("sure", 0.0)
                bad = (spoke & (wrong > 0)).float().sum(0)
                good = (spoke & (right > 0)).float().sum(0)
                score = score - doubt * (bad / (bad + good + 1.0))[None, :]
            return ways, score
        weight = torch.log((right.T @ self.bag + smooth) /
                           (wrong.T @ self.bag + smooth))
        before = torch.log((right.sum(0) + smooth) /
                           (wrong.sum(0) + smooth))
        return ways, self.bag @ weight.T + before[None, :]

    def answer(self, learner: dict, shapes, origin, cases, train=None):
        """What the ways say to some cases: per case, whether it speaks,
        whether it is right, and the row of the query that spoke."""
        key = self._key(learner)
        rows = self.rows
        at = self._could(learner, shapes, cases).nonzero().flatten()
        speaks = torch.zeros(self.size, dtype=torch.bool, device=DEVICE)
        if learner.get("words", "off") != "off" and train is not None:
            # of the ways that could speak, the one the message's words say
            # most for -- and none where they say too little for any
            ways, score = self.evidence(learner, shapes, train)
            mine = score[rows["case"][at],
                         torch.searchsorted(ways, rows["shape"][at])]
            best = torch.full((len(self.cases),), -1e9,
                              device=DEVICE).scatter_reduce(
                0, rows["case"][at], mine, "amax")
            speaks[at] = (mine >= best[rows["case"][at]]) & \
                (mine >= learner.get("sure", 0.0))
        else:
            same = rows["shape"][at][:, None] == shapes[None, :]
            near = self.alike[origin][:, rows["case"][at]].T >= \
                learner["alike"]
            speaks[at] = (same & near).any(1)
        first, _ = self._first(key, speaks)
        said = first >= 0
        chosen = first.clamp(min=0)
        said &= rows["there"][chosen]
        return said, said & rows["right"][chosen], chosen

    def taught(self, learner: dict, train):
        """`learn`, and then every way that answers a case it was taught
        from wrongly is taken out, until none does."""
        shapes, origin, tried = self.learn(learner, train)
        for _ in range(30):
            if not len(shapes):
                break
            said, right, chosen = self.answer(learner, shapes, origin, train,
                                              train)
            wrong = (said & ~right).nonzero().flatten()
            if not len(wrong):
                break
            guilty = self.rows["shape"][chosen[wrong]][:, None] == \
                shapes[None, :]
            if learner.get("words", "off") == "off":
                guilty &= self.alike[origin][:, wrong].T >= learner["alike"]
            guilty = guilty.any(0)
            shapes, origin = shapes[~guilty], origin[~guilty]
        return shapes, origin, tried

    def judge(self, learner: dict, train, held) -> dict:
        """A learner taught some cases and asked the others."""
        shapes, origin, tried = self.taught(learner, train)
        if not len(shapes):
            return {"ways": 0, "right": 0, "wrong": 0, "tried": tried}
        said, right, _ = self.answer(learner, shapes, origin, held, train)
        return {"ways": int(len(torch.unique(shapes))),
                "right": int(right.sum()),
                "wrong": int((said & ~right).sum()), "tried": tried}

    def spoken(self, learner: dict, train, held):
        """`judge`, case by case: (which it answered, which rightly)."""
        shapes, origin, _ = self.taught(learner, train)
        if not len(shapes):
            none = torch.zeros(len(self.cases), dtype=torch.bool,
                               device=DEVICE)
            return none, none
        said, right, _ = self.answer(learner, shapes, origin, held, train)
        return said, right

    def read(self, shape: int) -> str:
        """A way's shape in words."""
        named = {at: token for token, at in self.tokens.items()}
        parts = []
        shape = int(shape)
        if shape < BASE:
            return named[shape]
        for _ in range(MOST + 2):
            parts.append(named[shape % BASE])
            shape //= BASE
        give, conds, kind = parts[0], [one for one in parts[1:-1] if one], \
            parts[-1]
        return kind + (" where " + " and ".join(reversed(conds))
                       if conds else "") + " " + give
