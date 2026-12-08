"""The pieces of the old system, each as a kind of answer the kernel may
learn to give (v707, roadmap 2). None uses a language model.

A piece looks at a message and the project and offers candidates: what it
would say, and for a change what it would do. A candidate is one more row
of the kernel's cache -- judged by the case's own check, taken up by the
loop where it pays, and spoken only for messages like the ones it was right
for. A piece decides nothing: it only makes what could be said.

    run      a call written in the message, run; a function run on an edge
    none     a written name the project has not got, said to be absent
    ask      nothing done, and asked what is meant
    edit     a small typed change: a constant set, a function renamed, a
             guard put in, a setting or a record's field set
    recall   an earlier turn of the talk, said back
    calc     arithmetic on the numbers of the message
    fact     whether one kind of thing is another (WordNet)
    shell    what is in a folder or a file of the project, read only
    code     a small function, found by search over a few building blocks
"""
from __future__ import annotations

import csv
import io
import json
import math
import re
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

from research.v707 import kernel as K

NUMBER = r"-?\d+(?:\.\d+)?"


def _turn(text: str, stance: str | None = None, **more) -> dict:
    reply: dict = {"text": text}
    if stance:
        reply["message"] = {"stance": stance}
    return {"reply": reply, **more}


def judged(case, turn: dict, edit) -> bool:
    """Whether a candidate is right, by the case's own check. A change is
    made to a copy of the project, and the check run there."""
    check = case.check
    try:
        if getattr(check, "changes", False):
            root = K.root_of(case.fixture)
            if edit is None:
                return bool(check(turn, root))
            with tempfile.TemporaryDirectory() as folder:
                copy = Path(folder) / case.fixture
                shutil.copytree(root, copy, ignore=shutil.ignore_patterns(
                    "__pycache__"))
                edit(copy)
                return bool(check(turn, copy))
        if edit is not None:
            return False            # asked a question, it changed the project
        return bool(check(turn, None))
    except Exception:                               # noqa: BLE001
        return False


# ------------------------------------------------------ what a message says

class Said:
    """What a message names of its project."""

    def __init__(self, case, tables: dict, words: list):
        self.case, self.tables = case, tables
        self.text = case.turns[-1]
        self.root = K.root_of(case.fixture)
        self.words = [word[:-2] if word.endswith("'s") else word
                      for word in words if word]
        symbols = tables["symbols"].rows if "symbols" in tables else []
        short = lambda row: row["name"].rpartition(".")[2]  # noqa: E731
        written = set(self.words) | set(re.findall(r"[A-Za-z_]\w*",
                                                   self.text))
        self.functions = [row for row in symbols
                          if row["kind"] in ("function", "method") and
                          short(row) in written and
                          not row["file"].startswith("tests/")]
        self.constants = [row for row in symbols
                          if row["kind"] == "constant" and
                          row["name"] in written]
        self.all_constants = [row for row in symbols
                              if row["kind"] == "constant"]
        names = {short(row) for row in symbols} | {row["name"]
                                                   for row in symbols}
        #: names written as code is, that the project has not got
        self.unknown = [word for at, word in enumerate(self.words)
                        if re.fullmatch(r"[A-Za-z_][A-Za-z0-9_]*", word) and
                        ("_" in word or (at and word != word.lower() and
                                         word != word.capitalize()))
                        and word not in names]
        self.numbers = re.findall(NUMBER, self.text.replace(",", ""))
        #: words a piece took as the message's own
        self.used: set = set()


def _module(file: str) -> str:
    return file[:-3].replace("/", ".")


# ---------------------------------------------------------------- run

#: what was run before, kept between runs of the loop (a project's code
#: does not change under it)
_KEPT = Path(tempfile.gettempdir()) / "v707-ran.json"
try:
    _RAN: dict = {tuple(key): value for key, value in
                  json.loads(_KEPT.read_text(encoding="utf-8"))}
except (OSError, ValueError):
    _RAN = {}


def keep_runs() -> None:
    _KEPT.write_text(json.dumps([[list(key), value] for key, value in
                                 _RAN.items()]), encoding="utf-8")
EDGES = ("[]", "0", "-1", "''", "None")


def _python(root: Path, code: str) -> str:
    key = (str(root), code)
    if key not in _RAN:
        try:
            done = subprocess.run([sys.executable, "-c", code], cwd=root,
                                  capture_output=True, text=True, timeout=20)
            lines = done.stdout.strip().splitlines()
            _RAN[key] = lines[-1] if lines else "!" + (
                done.stderr.strip().splitlines() or ["failed"])[-1]
        except subprocess.TimeoutExpired:
            _RAN[key] = "!it did not finish"
    return _RAN[key]


def _called(root: Path, before: str, call: str) -> str:
    return _python(root, (
        "import sys; sys.path.insert(0, '.')\n" + before + "\n"
        f"try:\n    print('=' + repr({call}))\n"
        "except Exception as bad:\n"
        "    print('!' + type(bad).__name__ + ': ' + str(bad))\n"))


def _result(out: str) -> str:
    if not out.startswith("="):
        return f"It raises {out[1:]}"
    value = out[1:]
    plain = value[1:-1] if value[:1] in "'\"" else value
    more = {"None": " (nothing)", "[]": " (empty: nothing)"}.get(value, "")
    return f"It gives {plain}{more}."


def run(said: Said) -> list:
    out = []
    if "```" in said.text:
        # code in the message, and a number to run it on
        parts = said.text.split("```")
        code = parts[1].split("\n", 1)[-1] if len(parts) > 2 else ""
        names = re.findall(r"^def (\w+)\(", code, re.M)
        numbers = re.findall(NUMBER, parts[0] + parts[-1])
        if len(names) == 1 and numbers:
            found = _called(said.root, code, f"{names[0]}({numbers[-1]})")
            out.append(("run", "run:block", 1, _turn(_result(found)), None))
        return out
    by_name = {row["name"].rpartition(".")[2]: row for row in said.functions}
    for name, args in re.findall(r"([A-Za-z_]\w*)\((.*)\)", said.text):
        if name in by_name and "." not in by_name[name]["name"]:
            found = _called(
                said.root,
                f"from {_module(by_name[name]['file'])} import {name}",
                f"{name}({args})")
            out.append(("run", "run:call", 2, _turn(_result(found)), None))
    if out:
        return out
    params = said.tables["params"].rows if "params" in said.tables else []
    for name, row in by_name.items():
        if "." in row["name"]:
            continue
        count = sum(one["name"] == row["name"] and one["file"] == row["file"]
                    for one in params)
        if not count:
            continue
        for edge in EDGES:
            found = _called(
                said.root, f"from {_module(row['file'])} import {name}",
                f"{name}({', '.join([edge] + [repr('')] * (count - 1))})")
            out.append(("run", f"run:edge:{edge}", 1, _turn(_result(found)),
                        None))
    return out


# ------------------------------------------------------------ none, ask

def none(said: Said) -> list:
    return [("none", "none:name", 1, _turn(
        f"No, there is no {word}: it does not exist in the project."), None)
        for word in said.unknown[:1]]


def ask(said: Said) -> list:
    return [("ask", "ask", 0, _turn(
        "I am not sure what you mean. Which one, and what should it be?",
        "unknown"), None)]


# ---------------------------------------------------------------- edit

def _set_constant(file: str, name: str, value: str):
    def edit(root: Path) -> None:
        path = root / file
        text = path.read_text(encoding="utf-8")
        path.write_text(re.sub(rf"^{name}\s*=.*$", f"{name} = {value}", text,
                               count=1, flags=re.M), encoding="utf-8")
    return edit


def _rename(old: str, new: str):
    def edit(root: Path) -> None:
        for path in root.rglob("*.py"):
            text = path.read_text(encoding="utf-8")
            if re.search(rf"\b{old}\b", text):
                path.write_text(re.sub(rf"\b{old}\b", new, text),
                                encoding="utf-8")
    return edit


def _guard(file: str, name: str, param: str, error: str):
    def edit(root: Path) -> None:
        path = root / file
        lines = path.read_text(encoding="utf-8").split("\n")
        for at, line in enumerate(lines):
            if re.match(rf"\s*def {name}\(", line):
                end = at
                while not lines[end].rstrip().endswith(":"):
                    end += 1
                indent = " " * (len(line) - len(line.lstrip()) + 4)
                lines.insert(end + 1, f"{indent}if not {param}:")
                lines.insert(end + 2, f"{indent}    raise {error}("
                                      f"'nothing given')")
                break
        path.write_text("\n".join(lines), encoding="utf-8")
    return edit


def _set_setting(file: str, key: str, value: str):
    def edit(root: Path) -> None:
        path = root / file
        text = path.read_text(encoding="utf-8")
        path.write_text(re.sub(rf"^(\s*{key}:\s*).*$", rf"\g<1>{value}", text,
                               count=1, flags=re.M), encoding="utf-8")
    return edit


def _set_field(file: str, naming: str, named: str, field: str, value: str):
    def edit(root: Path) -> None:
        path = root / file
        text = path.read_text(encoding="utf-8")
        if file.endswith(".csv"):
            rows = list(csv.DictReader(io.StringIO(text)))
            for row in rows:
                if row.get(naming) == named:
                    row[field] = value
            stream = io.StringIO()
            writer = csv.DictWriter(stream, fieldnames=list(rows[0]),
                                    lineterminator="\n")
            writer.writeheader()
            writer.writerows(rows)
            path.write_text(stream.getvalue(), encoding="utf-8")
        else:
            rows = json.loads(text)
            for row in rows:
                if row.get(naming) == named:
                    row[field] = float(value) if "." in value else int(value)
            path.write_text(json.dumps(rows, indent=2) + "\n",
                            encoding="utf-8")
    return edit


def edit(said: Said) -> list:
    out = []
    done = lambda what: _turn(f"Changed: {what}.")          # noqa: E731
    for row in said.constants:
        for number in said.numbers:
            out.append(("edit", "edit:constant", 2, done(
                f"{row['name']} = {number}"),
                _set_constant(row["file"], row["name"], number)))
    # a value written as a constant's own is (a version, 1.3.0)
    for word in said.words:
        if re.fullmatch(r"\d+(\.\d+){2,}", word):
            alike = [row for row in said.all_constants
                     if re.fullmatch(r"\d+(\.\d+){2,}",
                                     str(row.get("value", "")))]
            if len(alike) == 1:
                out.append(("edit", "edit:constant:like", 1, done(
                    f"{alike[0]['name']} = {word!r}"), _set_constant(
                        alike[0]["file"], alike[0]["name"], repr(word))))
    params = said.tables["params"].rows if "params" in said.tables else []
    for row in said.functions:
        name = row["name"].rpartition(".")[2]
        for new in said.unknown:
            if re.fullmatch(r"[A-Z]\w*(Error|Exception)", new):
                first = [one["param"] for one in params
                         if one["name"] == row["name"] and
                         one["file"] == row["file"]][:1]
                if first:
                    out.append(("edit", "edit:guard", 2, done(
                        f"{name} raises {new} given nothing"),
                        _guard(row["file"], name, first[0], new)))
            else:
                out.append(("edit", "edit:rename", 2, done(
                    f"{name} is now {new}"), _rename(name, new)))
    lower = [word.lower() for word in said.words]
    for path in sorted(said.root.glob("*.y*ml")):
        for key in re.findall(r"^\s*(\w+):\s*\S", path.read_text(
                encoding="utf-8"), re.M):
            if key in lower or key.replace("_", " ") in said.text.lower():
                for number in said.numbers:
                    out.append(("edit", "edit:setting", 2, done(
                        f"{key}: {number}"),
                        _set_setting(path.name, key, number)))
    for name, table in said.tables.items():
        if table.kind != "data" or not name.endswith(":"):
            continue
        naming = "name" if "name" in table.textual else (
            table.textual[0] if table.textual else None)
        if naming is None:
            continue
        for row in table.rows:
            if str(row.get(naming)) not in said.words and \
                    str(row.get(naming)).lower() not in said.text.lower():
                continue
            for field in table.numeric:
                if field in lower:
                    for number in said.numbers:
                        out.append(("edit", "edit:record", 3, done(
                            f"{row[naming]}'s {field} is {number}"),
                            _set_field(name[:-1], naming, str(row[naming]),
                                       field, number)))
    return out


# -------------------------------------------------------------- recall

def recall(said: Said) -> list:
    earlier = said.case.turns[:-1]
    if not earlier:
        return []
    asked = {word.lower() for word in said.words if len(word) >= 3}
    shared = [len(asked & {word.lower() for word in K._words(turn)})
              for turn in earlier]
    out = []
    latest = [at for at, count in enumerate(shared) if count]
    if latest:
        out.append(("recall", "recall:latest", 1, _turn(earlier[latest[-1]]),
                    None))
        most = max(range(len(earlier)), key=lambda at: (shared[at], at))
        out.append(("recall", "recall:most", 1, _turn(earlier[most]), None))
    out.append(("recall", "recall:last", 0, _turn(earlier[-1]), None))
    return out


# ---------------------------------------------------------------- calc

def _prime(number: float) -> bool:
    return number == int(number) and number > 1 and all(
        int(number) % one for one in range(2, int(number ** 0.5) + 1))


def calc(said: Said) -> list:
    numbers = [float(one) for one in said.numbers]
    if not numbers or "```" in said.text:
        return []
    out = []

    def offer(name: str, value) -> None:
        if isinstance(value, bool):
            text = "Yes." if value else "No."
        else:
            if isinstance(value, complex) or math.isnan(value) or \
                    math.isinf(value):
                return
            text = f"{K._number(value)}."
        out.append(("calc", f"calc:{name}", len(numbers), _turn(text), None))
    a = numbers[0]
    try:
        offer("root", math.sqrt(a) if a >= 0 else float("nan"))
        offer("square", a * a)
        offer("half", a / 2)
        offer("prime", _prime(a))
        if len(numbers) >= 2:
            b = numbers[1]
            offer("add", a + b)
            offer("less", a - b)
            offer("times", a * b)
            offer("over", a / b if b else float("nan"))
            offer("power", a ** b if abs(b) <= 64 and abs(a) <= 1e6
                  else float("nan"))
            offer("percent", a * b / 100)
            offer("divides", bool(b) and a % b == 0)
        if len(numbers) >= 3:
            offer("total", sum(numbers))
    except (OverflowError, ValueError, ZeroDivisionError):
        pass
    return out


# ---------------------------------------------------------------- fact

_NET = None


def _nouns(word: str) -> list:
    global _NET
    if _NET is None:
        from nltk.corpus import wordnet
        _NET = wordnet
    return _NET.synsets(word, pos="n")


def fact(said: Said) -> list:
    if said.case.project or "```" in said.text:
        return []
    try:
        named = [(word, _nouns(word.lower())) for word in said.words[1:]
                 if len(word) >= 3 and word.isalpha()]
    except Exception:                               # noqa: BLE001
        return []
    named = [(word, some) for word, some in named if some]
    if len(named) < 2:
        return []
    kinds = set(named[-1][1])
    is_one = any(kinds & set(sense.closure(lambda one: one.hypernyms() +
                                           one.instance_hypernyms()))
                 for sense in named[0][1])
    if not is_one:
        # no is said only of two kinds near enough to be told apart (a
        # whale and a fish); of things far apart nothing is said
        near = max((common.min_depth() for one in named[0][1]
                    for other in named[-1][1]
                    for common in one.lowest_common_hypernyms(other)),
                   default=0)
        if near < 6:
            return []
    # the two things asked about are the message's own, as a project's
    # names are: not words a kind of message is known by
    said.used |= {named[0][0].lower(), named[-1][0].lower()}
    return [("fact", "fact:is-a", 2, _turn("Yes." if is_one else "No."),
             None)]


# --------------------------------------------------------------- shell

def shell(said: Said) -> list:
    if not said.case.project:
        return []
    out = []
    lower = {word.lower() for word in said.words}
    paths = [path for path in sorted(said.root.rglob("*"))
             if "__pycache__" not in path.parts]
    show = lambda some: ", ".join(some) if some else "nothing"   # noqa: E731
    for path in paths:
        relative = path.relative_to(said.root).as_posix()
        if path.name.lower() not in lower and relative.lower() not in lower:
            continue
        if path.is_dir():
            inside = sorted(one.name for one in path.iterdir()
                            if one.name != "__pycache__")
            out.append(("shell", "shell:list", 1, _turn(show(inside)), None))
            out.append(("shell", "shell:list:python", 1, _turn(show(
                [one for one in inside if one.endswith(".py")])), None))
            continue
        try:
            text = path.read_text(encoding="utf-8")
        except UnicodeDecodeError:
            continue
        lines = text.splitlines()
        out.append(("shell", "shell:lines", 1, _turn(f"{len(lines)} lines."),
                    None))
        out.append(("shell", "shell:words", 1,
                    _turn(f"{len(text.split())} words."), None))
        if lines:
            out.append(("shell", "shell:first", 1, _turn(lines[0]), None))
            out.append(("shell", "shell:last", 1, _turn(lines[-1]), None))
    kinds = {path.suffix[1:].lower() for path in paths if path.is_file()}
    for kind in sorted(kinds & lower):
        out.append(("shell", "shell:count", 1, _turn(str(sum(
            path.suffix[1:].lower() == kind for path in paths)) + "."), None))
    for word in said.unknown + [row["name"] for row in said.constants] + [
            row["name"].rpartition(".")[2] for row in said.functions]:
        files = []
        for path in paths:
            if path.is_file() and path.suffix in (".py", ".yaml", ".yml",
                                                  ".csv", ".json"):
                if re.search(rf"\b{re.escape(word)}\b",
                             path.read_text(encoding="utf-8")):
                    files.append(path.relative_to(said.root).as_posix())
        out.append(("shell", "shell:search", 1, _turn(show(files)), None))
        break
    return out


# ---------------------------------------------------------------- code

#: what a small function may be built of: its body, over arguments a (and b)
BLOCKS = (
    "max(a)", "min(a)", "sum(a)", "len(a)", "sorted(a)", "sorted(a)[-2]",
    "sorted(set(a))[-2]", "a[::-1]", "a == a[::-1]", "sum(a) / len(a)",
    "list(dict.fromkeys(a))", "a % 2 == 0", "a % 2 == 1", "a * 2", "a * 3",
    "a * a", "abs(a)", "a.upper()", "a.lower()", "a.title()", "a.split()",
    "len(a.split())", "sum(int(one) for one in str(a))",
    "sum(one in 'aeiou' for one in a.lower())", "a.count(b)", "a + b",
    "a * b", "a - b", "a * 9 / 5 + 32", "(a - 32) * 5 / 9",
    "math.factorial(a)", "math.gcd(a, b)", "a ** b", "a in b", "b in a",
    "[one for one in a if one % 2 == 0]", "[one * 2 for one in a]",
    "' '.join(a.split()[::-1])", "sorted(a, reverse=True)", "a[0]", "a[-1]",
    "[one for one in a if one]", "str(a)", "int(a)", "round(a)",
)


def code(said: Said) -> list:
    """Every building block, as a function of the name the message writes
    (or `f`). Which is right the case's check says, as for any candidate;
    the blocks are tried by running them, never by a model."""
    if said.case.project or "```" in said.text or len(said.case.turns) > 1:
        return []
    named = re.search(r"\b([a-z_]\w*)\((\w+(?:, *\w+)*)?\)", said.text)
    entry = named.group(1) if named else "f"
    out = []
    for body in BLOCKS:
        count = 2 if re.search(r"\bb\b", body) else 1
        source = f"import math\n\ndef {entry}({', '.join('ab'[:count])}):" \
                 f"\n    return {body}\n"
        out.append(("code", f"code:{body}", 1, _turn(
            f"```python\n{source}```", code=source, entry=entry,
            answer={"code": {"answer": {"code": source, "entry": entry,
                                        "language": "python"}}}), None))
    return out


PIECES = {"run": run, "none": none, "ask": ask, "edit": edit,
          "recall": recall, "calc": calc, "fact": fact, "shell": shell,
          "code": code}


def candidates(case, tables: dict, words: list, pieces: tuple) -> tuple:
    """[(kind, token, how much of the message it uses, the turn it would
    answer with, the change it would make or None)], and the words of the
    message the pieces took as its own."""
    said = Said(case, tables, words)
    out = []
    for name in pieces:
        try:
            out += PIECES[name](said)
        except Exception:                           # noqa: BLE001
            continue
    return out, said.used
