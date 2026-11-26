#!/usr/bin/env python3
"""wall_waits.py — every wall-clock time limit in scripts/land.py is listed in scripts/wall-waits.txt with its reason.

A wall-clock limit on work fails under load: the work waits for a CPU and the limit runs out first (a 120 s alarm cut a
check that needed 28.7 s of CPU at load 47-51). The limits land.py keeps are hang ceilings on calls that use almost no
CPU, and waits for outside events (CI on the server, the network). This check keeps that true: a new limit fails until
it is listed with its reason, a listed limit no longer in the code fails, and a scan that compares nothing fails.

Found: a timeout=<value> keyword, and the second argument of communicate_or_kill(p, <value>), with the function it is
in. A number is recorded as written; a name read from a module constant or a `self.<name> = <number>` assignment is
recorded as "name = number", so a changed value is a difference too; any other name (a parameter passed through) is
recorded as written.

  python3 scripts/wall_waits.py           check (exit 1 on a difference, 2 when nothing was compared)
  python3 scripts/wall_waits.py --list    print what the scan finds, in the list's form
"""
from __future__ import annotations

import ast
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
LIST = ROOT / "scripts" / "wall-waits.txt"
FILES = ("scripts/land.py",)
REASON_MIN = 20


def _number(n: ast.AST):
    if isinstance(n, ast.Constant) and isinstance(n.value, (int, float)) and not isinstance(n.value, bool):
        return n.value
    return None


def scan(text: str) -> list[tuple[str, str]]:
    """(function, limit) for each wall-clock limit in one source"""
    tree = ast.parse(text)
    module = {t.id: _number(st.value) for st in tree.body if isinstance(st, ast.Assign) for t in st.targets
              if isinstance(t, ast.Name) and _number(st.value) is not None}
    attrs: dict[str, float] = {}
    for st in ast.walk(tree):
        if isinstance(st, ast.Assign) and _number(st.value) is not None:
            for t in st.targets:
                if isinstance(t, ast.Attribute) and isinstance(t.value, ast.Name) and t.value.id == "self":
                    attrs[t.attr] = _number(st.value)

    def limit(n: ast.AST) -> str:
        text = ast.unparse(n)
        if isinstance(n, ast.Name) and n.id in module:
            return f"{text} = {module[n.id]:g}"
        if isinstance(n, ast.Attribute) and isinstance(n.value, ast.Name) and n.value.id == "self" and n.attr in attrs:
            return f"{text} = {attrs[n.attr]:g}"
        return text
    funcs = [n for n in ast.walk(tree) if isinstance(n, (ast.FunctionDef, ast.AsyncFunctionDef))]

    def owner(line: int) -> str:
        best = None
        for f in funcs:
            if f.lineno <= line <= (f.end_lineno or f.lineno) and (best is None or f.lineno >= best.lineno):
                best = f
        return best.name if best else "<module>"

    out = []
    for node in ast.walk(tree):
        if not isinstance(node, ast.Call):
            continue
        for kw in node.keywords:
            if kw.arg == "timeout" and not (isinstance(kw.value, ast.Constant) and kw.value.value is None):
                out.append((owner(node.lineno), limit(kw.value)))
        f = node.func
        name = f.id if isinstance(f, ast.Name) else f.attr if isinstance(f, ast.Attribute) else ""
        if name == "communicate_or_kill" and len(node.args) >= 2:
            out.append((owner(node.lineno), limit(node.args[1])))
    return out


def found(root: Path | None = None) -> dict[tuple[str, str, str], int]:
    root = ROOT if root is None else root
    got: dict[tuple[str, str, str], int] = {}
    for rel in FILES:
        for fn, lim in scan((root / rel).read_text(encoding="utf-8")):
            got[(rel, fn, lim)] = got.get((rel, fn, lim), 0) + 1
    return got


def listed(path: Path | None = None) -> tuple[dict[tuple[str, str, str], str], list[str]]:
    """({(file, function, limit): reason}, problems)"""
    path = LIST if path is None else path
    out: dict[tuple[str, str, str], str] = {}
    probs = []
    for i, ln in enumerate(path.read_text(encoding="utf-8").splitlines(), 1):
        if not ln.strip() or ln.startswith("#"):
            continue
        cols = ln.split("\t")
        if len(cols) != 4:
            probs.append(f"{path.name}:{i}: expected 4 tab-separated columns")
            continue
        key = tuple(cols[:3])
        if key in out:
            probs.append(f"{path.name}:{i}: listed twice: {' '.join(key)}")
        if len(cols[3].strip()) < REASON_MIN:
            probs.append(f"{path.name}:{i}: the reason is shorter than {REASON_MIN} characters")
        out[key] = cols[3]
    return out, probs


def check(root: Path | None = None, path: Path | None = None) -> tuple[int, list[str]]:
    """(limits compared, problems); the defaults are read when called, so a caller that points ROOT / LIST elsewhere
    is the one checked"""
    got = found(root)
    lst, probs = listed(path)
    for k in sorted(set(got) - set(lst)):
        probs.append(f"not listed: {' '.join(k)} (bound the work by CPU, or list the limit with why load cannot fail it)")
    for k in sorted(set(lst) - set(got)):
        probs.append(f"listed but no longer in the code: {' '.join(k)} (remove its line)")
    return len(set(got) & set(lst)), probs


def main(argv: list[str]) -> int:
    if argv[:1] == ["--list"]:
        for (rel, fn, lim), n in sorted(found().items()):
            print(f"{rel}\t{fn}\t{lim}\t({n} site(s))")
        return 0
    compared, probs = check()
    for p in probs:
        print(f"wall_waits: {p}", file=sys.stderr)
    print(f"wall_waits: {compared} limit(s) compared, {len(probs)} problem(s)")
    if compared == 0:
        print("wall_waits: nothing compared (the scan or the list is broken)", file=sys.stderr)
        return 2
    return 1 if probs else 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
