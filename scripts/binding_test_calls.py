#!/usr/bin/env python3
"""Every function compiled only for the wasm package and for the tests is called by the tests' build.

A function behind `#[cfg(any(feature = "wasm", test))]` that only `src/wasm.rs` calls has no
caller in the native test build, where `src/wasm.rs` does not exist: clippy stops there with
"never used", and nothing native has looked at what the function gives. This check needs no build.

Read are all files under src/. For each such function that is private or `pub(crate)`, a use is
its name in the same file, or `::name` / `.name` in another one; `src/wasm.rs` does not count,
nor do comments, strings, `use` lines, module paths (`name::`) and the function's own body. A name
is a name: two functions called alike cover each other, so this can miss one and clippy still
decides. No function found is a failure.

    python3 scripts/binding_test_calls.py
"""
from __future__ import annotations

import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
WASM = "src/wasm.rs"
CFG = re.compile(r'#\[cfg\(any\((?=[^\]]*feature = "wasm")(?=[^\]]*\btest\b)[^\]]*\)\)\]')
AFTER = re.compile(r"(?:\s*#\[[^\]]*\])*\s*(?:pub\(crate\)\s+)?(?:const\s+)?fn\s+(\w+)")
STRING = re.compile(r'(?<!\w)r(#*)"(?:.|\n)*?"\1|"(?:\\.|[^"\\])*"|\'(?:\\.|[^\'\\])\'', re.S)
LINE_COMMENT = re.compile(r"//[^\n]*")
USE = re.compile(r"^\s*(?:pub(?:\([a-z]+\))?\s+)?use\s[^;]*;", re.M)


def spaces(m: re.Match[str]) -> str:
    return re.sub(r"[^\n]", " ", m.group(0))


def blank(text: str) -> str:
    """Line comments, and strings but for those inside `#[cfg(...)]`, as spaces; same length."""
    out, at = [], 0
    token = re.compile(f"(?P<c>{LINE_COMMENT.pattern})|(?P<a>{CFG.pattern})|(?:{STRING.pattern.replace('(#*)', '(?P<h>#*)').replace(chr(92) + '1', '(?P=h)')})")
    for m in token.finditer(text):
        out += [text[at:m.start()], m.group(0) if m.group("a") else spaces(m)]
        at = m.end()
    return "".join(out) + text[at:]


def body_end(code: str, start: int) -> int:
    """The end of the function that starts at `start`: its closing brace."""
    depth = 0
    for i in range(code.index("{", start), len(code)):
        depth += {"{": 1, "}": -1}.get(code[i], 0)
        if depth == 0:
            return i + 1
    return len(code)


def check(root: Path) -> tuple[list[str], int]:
    files = {}
    for p in sorted((root / "src").rglob("*.rs")):
        rel = p.relative_to(root).as_posix()
        if rel != WASM:
            files[rel] = blank(p.read_text(encoding="utf-8"))
    callers = {rel: USE.sub(spaces, code) for rel, code in files.items()}
    problems, found = [], 0
    for rel, code in files.items():
        for cfg in CFG.finditer(code):
            m = AFTER.match(code, cfg.end())
            if not m:
                continue
            found += 1
            name, end = m.group(1), body_end(code, m.end())
            own = callers[rel][: m.start()] + callers[rel][end:]
            here = re.search(rf"(?<!\bfn )(?<!\bmod )\b{name}\b(?!\s*::\s*\w)", own)
            there = any(re.search(rf"(?:::|\.)\s*{name}\b(?!\s*::\s*\w)", c) for r, c in callers.items() if r != rel)
            if not here and not there:
                line = code.count("\n", 0, m.start(1)) + 1
                problems.append(f"{rel}:{line}: `{name}` has no caller outside {WASM}: add a native test that checks what it gives")
    return problems, found


def main() -> int:
    for stream in (sys.stdout, sys.stderr):
        try:
            stream.reconfigure(encoding="utf-8")
        except (AttributeError, ValueError):
            pass
    problems, found = check(ROOT)
    for p in problems:
        print(f"error: {p}", file=sys.stderr)
    if found == 0:
        print("error: compared nothing (no function behind a wasm-or-test cfg)", file=sys.stderr)
        return 1
    print(f"binding_test_calls: {found} functions, {len(problems)} problems")
    return 1 if problems else 0


if __name__ == "__main__":
    sys.exit(main())
