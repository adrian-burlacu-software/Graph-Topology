"""A project as collections of flat records (v707): read here from its files
with nothing but the standard library, so the kernel stands on its own.

    symbols   name, kind (function, class, method, constant), file, line,
              lines, doc, value, owner
    params    name, file, param          raises   name, file, raise
    calls     name, file, call           uses     name, file, user, test
    files     file, lines
    <path>:<place>   the records of a data file (CSV, JSON, YAML)

A value is text or a number; nothing else is kept.
"""
from __future__ import annotations

import ast
import csv
import io
import json
from pathlib import Path


def _number(text):
    if isinstance(text, (int, float)) and not isinstance(text, bool):
        return text
    if not isinstance(text, str):
        return None
    try:
        return int(text)
    except ValueError:
        try:
            return float(text)
        except ValueError:
            return None


def _plain(row: dict) -> dict:
    out = {}
    for key, value in row.items():
        if not isinstance(key, str) or isinstance(value, bool):
            continue
        number = _number(value)
        if number is not None:
            out[key] = number
        elif isinstance(value, str) and value:
            out[key] = value
    return out


def _records(found, path: str, out: dict, place: str = "") -> None:
    if isinstance(found, list) and found and all(
            isinstance(one, dict) for one in found):
        rows = [_plain(one) for one in found]
        if len(rows) >= 2:
            out[f"{path}:{place}"] = rows
    elif isinstance(found, dict):
        plain = [{"name": key, "value": value}
                 for key, value in _plain(found).items()]
        if len(plain) >= 2 and not place:
            out[f"{path}:settings"] = plain
        for key, value in found.items():
            if isinstance(value, (list, dict)):
                _records(value, path, out, str(key))


def _is_test(path: str) -> bool:
    name = path.rpartition("/")[2]
    return name.startswith("test_") or path.startswith("tests/")


def _python(path: str, text: str, out: dict) -> None:
    try:
        tree = ast.parse(text)
    except SyntaxError:
        return
    test = _is_test(path)

    def function(node, owner: str) -> None:
        name = f"{owner}.{node.name}" if owner else node.name
        out["symbols"].append({
            "name": name, "kind": "method" if owner else "function",
            "file": path, "line": node.lineno,
            "lines": node.end_lineno - node.lineno + 1,
            "doc": ast.get_docstring(node) or "", "owner": owner})
        for one in node.args.posonlyargs + node.args.args + \
                node.args.kwonlyargs:
            if one.arg not in ("self", "cls"):
                out["params"].append({"name": name, "file": path,
                                      "param": one.arg})
        seen = set()
        for inner in ast.walk(node):
            if isinstance(inner, ast.Raise) and inner.exc is not None:
                what = inner.exc.func if isinstance(inner.exc, ast.Call) \
                    else inner.exc
                said = getattr(what, "id", None) or getattr(what, "attr",
                                                            None)
                if said:
                    out["raises"].append({"name": name, "file": path,
                                          "raise": said})
            if isinstance(inner, ast.Call):
                called = getattr(inner.func, "id", None) or getattr(
                    inner.func, "attr", None)
                if called and ("call", called) not in seen:
                    seen.add(("call", called))
                    out["_calls"].append({"name": name, "file": path,
                                          "call": called})
            used = inner.id if isinstance(inner, ast.Name) else \
                inner.attr if isinstance(inner, ast.Attribute) else None
            if used and ("use", used) not in seen:
                seen.add(("use", used))
                out["_uses"].append({"name": used, "file": path,
                                     "user": name,
                                     "test": name if test else ""})

    for node in tree.body:
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
            function(node, "")
        elif isinstance(node, ast.ClassDef):
            out["symbols"].append({
                "name": node.name, "kind": "class", "file": path,
                "line": node.lineno,
                "lines": node.end_lineno - node.lineno + 1,
                "doc": ast.get_docstring(node) or "", "owner": ""})
            for inner in node.body:
                if isinstance(inner, (ast.FunctionDef,
                                      ast.AsyncFunctionDef)):
                    function(inner, node.name)
        elif isinstance(node, ast.Assign) and len(node.targets) == 1 and \
                isinstance(node.targets[0], ast.Name):
            try:
                value = ast.literal_eval(node.value)
            except (ValueError, SyntaxError):
                continue
            number = _number(value)
            out["symbols"].append({
                "name": node.targets[0].id, "kind": "constant",
                "file": path, "line": node.lineno, "lines": 1, "doc": "",
                "value": number if number is not None else str(value),
                "owner": ""})


def read(root) -> dict:
    """The project under a folder, as collections of records."""
    root = Path(root)
    out: dict = {"symbols": [], "params": [], "raises": [], "_calls": [],
                 "_uses": [], "files": []}
    data: dict = {}
    for one in sorted(root.rglob("*")):
        if not one.is_file() or "__pycache__" in one.parts:
            continue
        path = one.relative_to(root).as_posix()
        try:
            text = one.read_text(encoding="utf-8")
        except UnicodeDecodeError:
            continue
        out["files"].append({"file": path, "lines": len(text.splitlines())})
        if path.endswith(".py"):
            _python(path, text, out)
        elif path.endswith(".csv"):
            _records(list(csv.DictReader(io.StringIO(text))), path, data)
        elif path.endswith(".json"):
            try:
                _records(json.loads(text), path, data)
            except ValueError:
                pass
        elif path.endswith((".yaml", ".yml")):
            try:
                import yaml
                _records(yaml.safe_load(text), path, data)
            except Exception:                       # noqa: BLE001
                pass
    # a call or a use is the project's where it names one of its symbols
    short = {row["name"].rpartition(".")[2]: row["name"]
             for row in out["symbols"]}
    out["calls"] = [{**row, "call": short[row["call"]]}
                    for row in out.pop("_calls") if row["call"] in short]
    out["uses"] = [{**row, "name": short[row["name"]]}
                   for row in out.pop("_uses")
                   if row["name"] in short and
                   short[row["name"]] != row["user"]]
    out.update(data)
    return out
