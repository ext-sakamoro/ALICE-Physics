#!/usr/bin/env python3
"""Every read of an SDF field in src/ is a listed one.

A field answers through `&self`, so its walls and clearance may change between
any two reads; a read is trusted only when the check right before it covers it
(a token of `checked_reach` / `checked_reach_of`, a check-and-read entry) or
when the code is itself a field forwarding to another field (whose reader
checks the whole). This guard finds every call of the field accessors

    .distance(  .normal(  .distance_and_normal(  .query_distance(  .query_normal(  .step_limit(  .query_step_limit(

(or the same called as SdfField::name( or SdfQuery::name() in the production code of src/ (comments and `#[cfg(test)]` items left out),
groups them by file and enclosing function, and compares the counts with
scripts/field-read-sites.tsv:

    file <TAB> function <TAB> reads <TAB> kind <TAB> gate <TAB> how the reads are covered

`kind` is `checked` (each read is checked right before it is made, or the
entry checks and reads in one call), `forwarding` (a field or wrapper that
answers by reading another field) or `other` (a method of the same name on
something that is not a field, such as a triangle's normal).

`gate` of a `checked` row names the call that checks the reads and how often
it is made: `checked_reach*2` in the reading function itself, or
`caller>read_collider*2` in the named function that calls the reading one
(`src/file.rs:caller>...` when it is in another file); several are joined by `,`. The guard counts those calls in the
code (comments and test items left out) and compares both ways, so a check
that is dropped, or one that is added without the list, is a finding. `caller`
must also call the reading function. The other kinds have the gate `-`. A function with more reads than listed, or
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
GATE = re.compile(r"^(?:(?:(src/[\w/]+\.rs):)?(\w+)>)?(\w+)\*([1-9]\d*)$")
CALL = re.compile(r"(?<!fn )\b([a-z_]\w*)(?:::<[^>]*>)?\(")
KINDS = ("checked", "forwarding", "other")
ACCESSOR = re.compile(r"(?:\.|SdfField::|SdfQuery::)"
                      r"(distance|normal|distance_and_normal|step_limit"
                      r"|query_distance|query_normal|query_step_limit)\(")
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


def production_lines(root: pathlib.Path):
    """(file, enclosing function, code) of every production line of src/"""
    for path in sorted((root / "src").rglob("*.rs")):
        rel = path.relative_to(root).as_posix()
        lines = path.read_text(encoding="utf-8").split("\n")
        skip = test_spans(lines)
        fn = "-"
        for n, line in enumerate(lines):
            m = FN.match(line)
            if m:
                fn = m.group(1)
            if any(a <= n <= b for a, b in skip) or line.lstrip().startswith("//"):
                continue
            yield rel, fn, strip_comment(line)


def scan(root: pathlib.Path = ROOT) -> dict[tuple[str, str], int]:
    """(file, function) -> number of accessor calls in production code"""
    out: dict[tuple[str, str], int] = {}
    for rel, fn, code in production_lines(root):
        hits = len(ACCESSOR.findall(code))
        if hits:
            out[(rel, fn)] = out.get((rel, fn), 0) + hits
    return out


def scan_calls(root: pathlib.Path = ROOT) -> dict[tuple[str, str, str], int]:
    """(file, function, name) -> number of calls of `name` in that function"""
    out: dict[tuple[str, str, str], int] = {}
    for rel, fn, code in production_lines(root):
        for name in CALL.findall(code):
            out[(rel, fn, name)] = out.get((rel, fn, name), 0) + 1
    return out


def check_gates(gates: dict[tuple[str, str], str],
                calls: dict[tuple[str, str, str], int]) -> list[str]:
    """Every gate of a `checked` row is called as often as the row says, in the
    reading function or in the named caller of it"""
    errors = []
    for (file, fn), spec in sorted(gates.items()):
        for one in spec.split(","):
            m = GATE.match(one)
            if not m:
                errors.append(f"{file} {fn}: gate {one!r} is not `call*n` or `caller>call*n`")
                continue
            where, caller = m.group(1) or file, m.group(2) or fn
            name, want = m.group(3), int(m.group(4))
            got = calls.get((where, caller, name), 0)
            if got != want:
                errors.append(f"{file} {fn}: its gate {name} is called {got} time(s) in {caller}, "
                              f"{want} listed: a read lost its check, or the list is stale")
            if (where, caller) != (file, fn) and not calls.get((where, caller, fn), 0):
                errors.append(f"{file} {fn}: the named caller {caller} does not call it")
    return errors


def read_list(path: pathlib.Path = LIST) -> tuple[
        dict[tuple[str, str], int], dict[tuple[str, str], str], list[str]]:
    listed: dict[tuple[str, str], int] = {}
    gates: dict[tuple[str, str], str] = {}
    errors = []
    for n, raw in enumerate(path.read_text(encoding="utf-8").split("\n"), 1):
        if not raw.strip() or raw.startswith("#"):
            continue
        cols = raw.split("\t")
        if len(cols) != 6:
            errors.append(f"{path.name}:{n}: 6 tab-separated columns expected, got {len(cols)}")
            continue
        file, fn, reads, kind, gate, why = cols
        if kind not in KINDS:
            errors.append(f"{path.name}:{n}: kind {kind!r} is not one of {KINDS}")
        if not reads.isdigit() or int(reads) == 0:
            errors.append(f"{path.name}:{n}: reads {reads!r} is not a positive count")
            continue
        if kind == "checked":
            gates[(file, fn)] = gate
        elif gate != "-":
            errors.append(f"{path.name}:{n}: only a checked row has a gate, got {gate!r}")
        if len(why.strip()) < 12:
            errors.append(f"{path.name}:{n}: the reason is shorter than 12 characters")
        if (file, fn) in listed:
            errors.append(f"{path.name}:{n}: {file} {fn} is listed twice")
        listed[(file, fn)] = int(reads)
    return listed, gates, errors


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
    listed, gates, errors = read_list()
    errors += compare(found, listed)
    if not gates:
        errors.append("no checked row: no gate was compared")
    errors += check_gates(gates, scan_calls())
    for e in errors:
        print(f"field_read_guard: {e}")
    total = sum(found.values())
    print(f"field_read_guard: {total} field reads in {len(found)} functions compared, "
          f"{len(listed)} listed, {len(gates)} gates, {len(errors)} finding(s)")
    return 1 if errors else 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
