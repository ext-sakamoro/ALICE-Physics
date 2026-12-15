#!/usr/bin/env python3
"""Every read of an SDF field in src/ is a listed one.

A field answers through `&self`, so its walls and clearance may change between
any two reads; a read is trusted only when the check right before it covers it
(a token of `checked_reach` / `checked_reach_of`, a check-and-read entry) or
when the code is itself a field forwarding to another field (whose reader
checks the whole). This guard finds every call of the field accessors

    .distance(  .normal(  .distance_and_normal(  .query_distance(  .query_normal(

in the production code of src/ (comments and `#[cfg(test)]` items left out),
groups them by file and enclosing function, and compares the counts with
scripts/field-read-sites.tsv:

    file <TAB> function <TAB> reads <TAB> kind <TAB> how the reads are covered

`kind` is `checked` (each read is checked right before it is made, or the
entry checks and reads in one call), `forwarding` (a field or wrapper that
answers by reading another field) or `other` (a method of the same name on
something that is not a field, such as a triangle's normal). A function with more reads than listed, or
one not listed, fails: a new raw read cannot come in unnoticed; one with fewer
fails too, so the list follows the code. Finding no read at all fails (the
scan read nothing).

    python3 scripts/field_read_guard.py            check (exit 1 on a finding)
    python3 scripts/field_read_guard.py --list     print the scan as TSV rows

Author: Moroya Sakamoto
"""
import pathlib
import re
import sys

ROOT = pathlib.Path(__file__).resolve().parent.parent
LIST = ROOT / "scripts" / "field-read-sites.tsv"
KINDS = ("checked", "forwarding", "other")
ACCESSOR = re.compile(r"\.(distance|normal|distance_and_normal|query_distance|query_normal)\(")
FN = re.compile(r"^\s*(?:pub(?:\([a-z]+\))?\s+)?(?:const\s+)?(?:unsafe\s+)?fn\s+(\w+)")
TEST_ATTR = re.compile(r"^\s*#\[cfg\((?:test|all\(test\b[^]]*)\)\]")


def strip_comment(line: str) -> str:
    """The line without a `//` comment (string literals with `//` do not hold field reads)"""
    i = line.find("//")
    return line if i < 0 else line[:i]


def test_spans(lines: list[str]) -> list[tuple[int, int]]:
    """Line spans (0-based, inclusive) of the items under `#[cfg(test)]`: from the
    attribute to the brace that closes the item's first `{` (or the `;` of an
    item without a body)"""
    spans = []
    i = 0
    while i < len(lines):
        if TEST_ATTR.match(lines[i]):
            depth = 0
            opened = False
            j = i
            while j < len(lines):
                code = strip_comment(lines[j])
                if not opened and code.rstrip().endswith(";") and "{" not in code:
                    if j > i:
                        break
                for c in code:
                    if c == "{":
                        depth += 1
                        opened = True
                    elif c == "}":
                        depth -= 1
                if opened and depth == 0:
                    break
                j += 1
            spans.append((i, j))
            i = j + 1
        else:
            i += 1
    return spans


def scan(root: pathlib.Path = ROOT) -> dict[tuple[str, str], int]:
    """(file, function) -> number of accessor calls in production code"""
    out: dict[tuple[str, str], int] = {}
    for path in sorted((root / "src").rglob("*.rs")):
        rel = path.relative_to(root).as_posix()
        lines = path.read_text(encoding="utf-8").split("\n")
        skip = test_spans(lines)
        fn = "-"
        for n, line in enumerate(lines):
            m = FN.match(line)
            if m:
                fn = m.group(1)
            if any(a <= n <= b for a, b in skip):
                continue
            stripped = line.lstrip()
            if stripped.startswith("//"):
                continue
            hits = len(ACCESSOR.findall(strip_comment(line)))
            if hits:
                out[(rel, fn)] = out.get((rel, fn), 0) + hits
    return out


def read_list(path: pathlib.Path = LIST) -> tuple[dict[tuple[str, str], int], list[str]]:
    listed: dict[tuple[str, str], int] = {}
    errors = []
    for n, raw in enumerate(path.read_text(encoding="utf-8").split("\n"), 1):
        if not raw.strip() or raw.startswith("#"):
            continue
        cols = raw.split("\t")
        if len(cols) != 5:
            errors.append(f"{path.name}:{n}: 5 tab-separated columns expected, got {len(cols)}")
            continue
        file, fn, reads, kind, why = cols
        if kind not in KINDS:
            errors.append(f"{path.name}:{n}: kind {kind!r} is not one of {KINDS}")
        if not reads.isdigit() or int(reads) == 0:
            errors.append(f"{path.name}:{n}: reads {reads!r} is not a positive count")
            continue
        if len(why.strip()) < 12:
            errors.append(f"{path.name}:{n}: the reason is shorter than 12 characters")
        if (file, fn) in listed:
            errors.append(f"{path.name}:{n}: {file} {fn} is listed twice")
        listed[(file, fn)] = int(reads)
    return listed, errors


def compare(found: dict[tuple[str, str], int], listed: dict[tuple[str, str], int]) -> list[str]:
    errors = []
    for key in sorted(set(found) | set(listed)):
        f, l = found.get(key, 0), listed.get(key, 0)
        if f > l:
            errors.append(f"{key[0]} {key[1]}: {f} field read(s), {l} listed: an unlisted read "
                          "(check it right before it is made, then list it)")
        elif f < l:
            errors.append(f"{key[0]} {key[1]}: {f} field read(s), {l} listed: update the list")
    return errors


def main(argv: list[str]) -> int:
    found = scan()
    if "--list" in argv:
        for (file, fn), n in sorted(found.items()):
            print(f"{file}\t{fn}\t{n}")
        return 0
    if not found:
        print("field_read_guard: no field read found in src/ (the scan read nothing)")
        return 1
    listed, errors = read_list()
    errors += compare(found, listed)
    for e in errors:
        print(f"field_read_guard: {e}")
    total = sum(found.values())
    print(f"field_read_guard: {total} field reads in {len(found)} functions compared, "
          f"{len(listed)} listed, {len(errors)} finding(s)")
    return 1 if errors else 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
