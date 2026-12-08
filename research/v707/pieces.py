"""The pieces of the old system, each as a kind of answer the kernel may
learn to give (v707, roadmap 2). None but `write` uses a language model.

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
    write    a change to the project, or a function, written by a code model
             (roadmap 3: Adrian, 2026-12-08 -- a model may write a candidate;
             the case's check says whether it is right, the loop whether the
             piece is kept, likeness to taught messages whether it speaks)

Tried and taken out (roadmap 2, R7 and R8): `shell`, what is in a folder or
a file -- right for 21 of 27 shell cases, but the loop could not tell from
so few wordings when to use it (score 325 with it, 335 without); `code`, a
function from a table of building blocks -- a table of the cases' own
answers, which nothing is learnt from.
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


# ---------------------------------------------------------------- write

MODEL = Path(__file__).resolve().parents[2] / "llm" / \
    "Qwen2.5-Coder-3B-Instruct"
#: what the model wrote before, by what it was asked (greedy: the same
#: again), kept between runs
_WROTE_AT = Path(__file__).resolve().parents[2] / "state" / \
    "v707-written.json"
try:
    _WROTE: dict = json.loads(_WROTE_AT.read_text(encoding="utf-8"))
except (OSError, ValueError):
    _WROTE = {}

#: the most the model writes of an answer, in tokens
LONGEST = 500

CHANGE = (
    "The files of a small project:\n\n{files}\n{earlier}A message "
    "about it: \"{text}\"\n\nMake the change the message asks for. "
    "Answer with only what changes, nothing else:\n- each function, "
    "class or constant that changes or is new, whole, in a ```python "
    "block;\n- a data or settings file that changes, whole, as\n\n"
    "FILE: its/path\n```\nthe whole file\n```\n")
MAKE = (
    "{earlier}A message: \"{text}\"\n\nIf the message asks for a function to "
    "be written, write it in one code block (```python, or ```typescript "
    "where it asks for that), nothing else. Otherwise answer only NONE.")


def _files(root: Path) -> dict:
    return {path.relative_to(root).as_posix(): path.read_text(
        encoding="utf-8") for path in sorted(root.rglob("*"))
        if path.is_file() and "__pycache__" not in path.parts and
        "tests" not in path.parts and
        path.suffix in (".py", ".csv", ".json", ".yaml", ".yml")}


def _asked(case) -> str:
    earlier = "".join(f"Said before: \"{turn}\"\n" for turn in
                      case.turns[:-1])
    if not case.project:
        return MAKE.format(earlier=earlier, text=case.turns[-1])
    files = "".join(f"### {name}\n```\n{text}```\n\n" for name, text in
                    _files(K.root_of(case.fixture)).items() if text)
    return CHANGE.format(files=files, earlier=earlier, text=case.turns[-1])


def prewrite(cases: list) -> None:
    """The model asked of every case it was not yet asked of, in batches."""
    new = sorted({_asked(case) for case in cases} - set(_WROTE),
                 key=len)
    if not new:
        return
    import torch
    from research.v696.teach_meaning import Teacher
    model = Teacher(MODEL)
    for at in range(0, len(new), 8):
        batch = new[at:at + 8]
        for asked, reply in zip(batch, model.write(batch, longest=LONGEST)):
            _WROTE[asked] = reply[0]
        _WROTE_AT.write_text(json.dumps(_WROTE), encoding="utf-8")
    del model
    torch.cuda.empty_cache()


def _unit(lines: list, kind: str, name: str) -> tuple | None:
    """Where a function, class or constant of a name stands in a file's
    lines, if it stands there once: (first line, the line past it)."""
    form = rf"(\s*){name}\s*(:[^=]+)?=" if kind == "set" else \
        rf"(\s*)(async\s+)?{kind}\s+{name}\b"
    at = [one for one, line in enumerate(lines) if re.match(form, line)]
    if len(at) != 1:
        return None
    first = at[0]
    deep = len(lines[first]) - len(lines[first].lstrip())
    end = first + 1
    while end < len(lines) and (not lines[end].strip() or len(
            lines[end]) - len(lines[end].lstrip()) > deep or
            lines[end].lstrip()[:1] in ")]}"):
        end += 1
    while not lines[end - 1].strip():
        end -= 1
    while first and lines[first - 1].lstrip().startswith("@"):
        first -= 1
    return first, end, deep


def _changes(said, reply: str) -> dict | None:
    """{path: its text as it becomes}: each function, class or constant a
    reply writes put where the one of its name stands (a new one at the
    end of the file the message names, or of the one the reply changes
    besides), each data file it writes whole taken as it is; nothing where
    what comes of it cannot be read (Python compiles, JSON loads)."""
    import ast
    files, out = _files(said.root), {}
    # a data file written whole: under its name, or a block that is not
    # Python and shares most of its lines with one file alone
    data = [one for one in files if not one.endswith(".py")]
    for name, text in re.findall(
            r"(?:FILE:\s*(\S+)\s*\n)?```(?!python)\w*\n(.*?)```", reply,
            re.S):
        if name:
            last = name.strip("`*'\"").rpartition("/")[2]
            own = [one for one in data if one.rpartition("/")[2] == last]
        else:
            lines = {line.strip() for line in text.split("\n")
                     if line.strip()}
            share = {one: len(lines & {line.strip() for line in
                                       files[one].split("\n")})
                     for one in data}
            most = max(share.values(), default=0)
            own = [one for one in data if share[one] == most and
                   2 * most >= len(files[one].strip().split("\n"))]
        if len(own) == 1 and text.strip() != files[own[0]].strip():
            out[own[0]] = text if text.endswith("\n") else text + "\n"
    code = "\n".join(re.findall(r"```python\s*\n(.*?)```", reply, re.S))
    try:
        body = ast.parse(code).body
    except SyntaxError:
        return None
    wrote = code.split("\n")
    new, touched = [], []
    for node in body:
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
            kind, name = "def", node.name
        elif isinstance(node, ast.ClassDef):
            kind, name = "class", node.name
        elif isinstance(node, (ast.Assign, ast.AnnAssign)) and isinstance(
                getattr(node, "target", None) or node.targets[0], ast.Name):
            kind = "set"
            name = (getattr(node, "target", None) or node.targets[0]).id
        else:
            continue
        first = min([node.lineno] + [one.lineno for one in getattr(
            node, "decorator_list", [])])
        unit = wrote[first - 1:node.end_lineno]
        places = [(path, _unit(out.get(path, text).split("\n"), kind, name))
                  for path, text in files.items() if path.endswith(".py")]
        places = [(path, where) for path, where in places if where]
        if len(places) > 1:
            return None
        if not places:
            new.append(unit)
            continue
        path, (start, end, deep) = places[0]
        lines = out.get(path, files[path]).split("\n")
        out[path] = "\n".join(lines[:start] + [
            " " * deep + line if line.strip() else line for line in unit] +
            lines[end:])
        touched.append(path)
    if new:
        text = said.text.lower()
        named = [path for path in files if path.endswith(".py") and (
            path.rpartition("/")[2] in text or re.search(
                rf"\b{path.rpartition('/')[2][:-3]}\b", text))]
        into = named[0] if len(named) == 1 else touched[0] if touched \
            else None
        if into is None:
            return None
        out[into] = out.get(into, files[into]).rstrip("\n") + "".join(
            "\n\n\n" + "\n".join(unit) for unit in new) + "\n"
    out = {path: text for path, text in out.items() if text != files[path]}
    for path, text in out.items():
        try:
            if path.endswith(".py"):
                compile(text, path, "exec")
            elif path.endswith(".json"):
                json.loads(text)
        except (SyntaxError, ValueError):
            return None
    return out or None


def write(said: Said) -> list:
    reply = _WROTE.get(_asked(said.case))
    if not reply or reply.strip().upper().startswith("NONE"):
        return []
    size = len(said.words)
    if said.case.project:
        changes = _changes(said, reply)
        if not changes:
            return []

        def edit(root: Path) -> None:
            for name, text in changes.items():
                (root / name).write_text(text, encoding="utf-8")
        return [("write", "write:change", size, _turn(
            "Changed: " + ", ".join(sorted(changes)) + "."), edit)]
    block = re.search(r"```(\w*)\s*\n(.*?)```", reply, re.S)
    if not block:
        return []
    typed = block.group(1).lower() in ("ts", "typescript")
    name = re.search(r"function\s+(\w+)\s*\(" if typed
                     else r"^def\s+(\w+)\s*\(", block.group(2), re.M)
    if not name:
        return []
    answer = {"code": block.group(2), "entry": name.group(1),
              "language": "typescript" if typed else "python"}
    return [("write", "write:function", size, _turn(
        f"```{answer['language']}\n{block.group(2)}```",
        answer={"code": {"answer": answer}}), None)]


PIECES = {"write": write, "run": run, "none": none, "ask": ask, "edit": edit,
          "recall": recall, "calc": calc, "fact": fact}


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
