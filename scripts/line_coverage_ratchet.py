#!/usr/bin/env python3
"""Line-coverage ratchet: coverage may not fall below the recorded baseline.

Reads the table `cargo llvm-cov --summary-only` prints, or the line list
scripts/suite_parts.py coverage-join writes, and compares it with a baseline (one
`<file> <lines> <missed>` row per source file, plus a `TOTAL` row). It fails when

  * the baseline does not name the same way of counting and the same cargo profile
    (`# counting: ...`, `# profile: ...`): the two ways count other lines of the same run,
    so nothing is judged. What moved between the two files is printed all the same, or
  * the total line coverage falls by more than TOTAL_SLACK percentage points, or
  * a file that had at least MIN_LINES lines falls by more than FILE_SLACK points
    (a regression in one module is not hidden by growth elsewhere), or
  * a file of the baseline whose source is still there is missing from a line list, or
  * nothing was compared (no file row parsed, or no baseline row matched).

New files are reported, not failed; a removed file is dropped from the table silently
and reported for a line list. When the
coverage has risen, `--write` records the new numbers (the ratchet only moves up
when someone commits the baseline).

  cargo llvm-cov --lib --summary-only > coverage-summary.txt
  python3 scripts/line_coverage_ratchet.py --summary coverage-summary.txt
  python3 scripts/line_coverage_ratchet.py --summary coverage-summary.txt --write

  the weekly measure of the library and tests/, joined from its parts:
  python3 scripts/line_coverage_ratchet.py --lines coverage-lines.txt --baseline scripts/line-coverage-baseline-full.txt
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
BASELINE = HERE / "line-coverage-baseline.txt"
TOTAL_SLACK = 0.10
FILE_SLACK = 2.0
MIN_LINES = 50
# between two ways of counting: the slack, and 0.10 that the counting alone moved the total of one run
SHIFT_SLACK = 0.20
# the ways of counting: the table of llvm-cov, and the lcov lines, each source line once
TABLE, LINES = "llvm-cov-table", "lcov-lines"
# what the table of `cargo llvm-cov` is measured at when no profile is asked for
TABLE_NAMES = (TABLE, "test")


def parse_summary(text: str) -> dict[str, tuple[int, int]]:
    """`{file: (lines, missed lines)}` from the llvm-cov summary table, `TOTAL` included."""
    rows: dict[str, tuple[int, int]] = {}
    for line in text.splitlines():
        f = line.split()
        # Filename Regions Missed Cover Functions Missed Executed Lines Missed Cover ...
        if len(f) < 10 or not f[1].isdigit() or not f[7].isdigit() or not f[8].isdigit():
            continue
        rows[f[0]] = (int(f[7]), int(f[8]))
    return rows


def parse_baseline(text: str) -> dict[str, tuple[int, int]]:
    rows = {}
    for line in text.splitlines():
        f = line.split()
        if len(f) == 3 and not line.startswith("#"):
            rows[f[0]] = (int(f[1]), int(f[2]))
    return rows


def names_of(text: str) -> tuple[str, str] | None:
    """The way of counting and the profile a file names, or None if it does not name both once."""
    found = [[line.split(":", 1)[1].strip() for line in text.splitlines() if line.startswith(f"# {key}:")]
             for key in ("counting", "profile")]
    return (found[0][0], found[1][0]) if all(len(v) == 1 and v[0] for v in found) else None


def source_is_there(name: str) -> bool:
    return any((HERE.parent / d / name).is_file() for d in ("src", ""))


def pct(lines: int, missed: int) -> float:
    return 100.0 * (lines - missed) / lines if lines else 100.0


def missing(now: dict[str, tuple[int, int]], base: dict[str, tuple[int, int]]) -> list[str]:
    return sorted(set(base) - set(now) - {"TOTAL"})


def shift(old: dict[str, tuple[int, int]], new: dict[str, tuple[int, int]]) -> tuple[list[str], int]:
    """What moved between two files that are not judged against each other; (lines, files compared)"""
    out = []
    if "TOTAL" in old and "TOTAL" in new:
        a, b = pct(*old["TOTAL"]), pct(*new["TOTAL"])
        out.append(f"total: {a:.2f}% of {old['TOTAL'][0]} lines -> {b:.2f}% of {new['TOTAL'][0]} lines ({b - a:+.2f} pt)"
                   + (f"; TO EXPLAIN: a fall of more than {SHIFT_SLACK} pt" if b < a - SHIFT_SLACK else ""))
    both = sorted((set(old) & set(new)) - {"TOTAL"})
    moved = [(n, pct(*old[n]), pct(*new[n])) for n in both]
    row = "{}: {:.2f}% of {} lines -> {:.2f}% of {} lines".format
    big = [(n, a, b) for n, a, b in moved if old[n][0] >= MIN_LINES and b < a - FILE_SLACK]
    small = [(n, a, b) for n, a, b in moved if old[n][0] < MIN_LINES and b < a]
    gone = missing(new, old)
    out.append(f"files of {MIN_LINES} lines or more that are over {FILE_SLACK} pt lower, each TO EXPLAIN: {len(big)}")
    out += ["  " + row(n, a, old[n][0], b, new[n][0]) for n, a, b in big]
    out.append(f"files of the old baseline that are missing, each TO EXPLAIN: {len(gone)}")
    out += [f"  {n} ({'its source is there' if source_is_there(n) else 'its source is gone'})" for n in gone]
    out.append(f"files under {MIN_LINES} lines that fell: {len(small)}")
    out += ["  " + row(n, a, old[n][0], b, new[n][0]) for n, a, b in small]
    out.append(f"files that are new: {len(set(new) - set(old) - {'TOTAL'})}")
    return out, len(both)


def compare(now: dict[str, tuple[int, int]], base: dict[str, tuple[int, int]]) -> tuple[list[str], list[str], int]:
    """(errors, notes, files compared)"""
    errors, notes = [], []
    if "TOTAL" not in now:
        errors.append("the summary has no TOTAL row (compared nothing)")
    if "TOTAL" not in base:
        errors.append("the baseline has no TOTAL row (compared nothing)")
    compared = 0
    if "TOTAL" in now and "TOTAL" in base:
        a, b = pct(*base["TOTAL"]), pct(*now["TOTAL"])
        if b < a - TOTAL_SLACK:
            errors.append(f"total line coverage {b:.2f}% is below the baseline {a:.2f}% (slack {TOTAL_SLACK} pt)")
        elif b > a + TOTAL_SLACK:
            notes.append(f"total line coverage rose {a:.2f}% -> {b:.2f}%: record it with --write")
    for name, (lines, missed) in sorted(now.items()):
        if name == "TOTAL":
            continue
        if name not in base:
            notes.append(f"new file {name}: {pct(lines, missed):.2f}% of {lines} lines")
            continue
        compared += 1
        blines, bmissed = base[name]
        if blines < MIN_LINES:
            continue
        a, b = pct(blines, bmissed), pct(lines, missed)
        if b < a - FILE_SLACK:
            errors.append(f"{name}: line coverage {b:.2f}% is below the baseline {a:.2f}% (slack {FILE_SLACK} pt)")
    if compared == 0:
        errors.append("no file of the summary is in the baseline (compared nothing)")
    return errors, notes, compared


def baseline_text(now: dict[str, tuple[int, int]], names: tuple[str, str]) -> str:
    how = "`cargo llvm-cov --summary-only`" if names[0] == TABLE else "scripts/suite_parts.py coverage-join"
    out = [f"# counting: {names[0]}", f"# profile: {names[1]}",
           f"# line coverage of {how} per file: <file> <lines> <missed lines>",
           "# as a baseline written by scripts/line_coverage_ratchet.py --write; coverage may not fall below it"]
    out += [f"{name} {lines} {missed}" for name, (lines, missed) in sorted(now.items())]
    return "\n".join(out) + "\n"


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    given = ap.add_mutually_exclusive_group(required=True)
    given.add_argument("--summary", help="the output of `cargo llvm-cov --summary-only`")
    given.add_argument("--lines", help="the line list of scripts/suite_parts.py coverage-join")
    ap.add_argument("--baseline", default=str(BASELINE))
    ap.add_argument("--write", action="store_true", help="record the summary or the line list as the new baseline")
    args = ap.parse_args(argv)
    if args.summary:
        names = TABLE_NAMES
        now = parse_summary(Path(args.summary).read_text(encoding="utf-8", errors="replace"))
    else:
        text = Path(args.lines).read_text(encoding="utf-8")
        names, now = names_of(text), parse_baseline(text)
        if names is None or names[0] != LINES:
            print(f"error: {args.lines} is not a line list: it does not name the counting {LINES} and a profile", file=sys.stderr)
            return 1
    if args.write:
        if "TOTAL" not in now:
            print("error: the summary has no TOTAL row", file=sys.stderr)
            return 1
        Path(args.baseline).write_text(baseline_text(now, names), encoding="utf-8", newline="\n")
        print(f"wrote {len(now) - 1} files and TOTAL {pct(*now['TOTAL']):.2f}% to {args.baseline}")
        return 0
    bp = Path(args.baseline)
    text = bp.read_text(encoding="utf-8") if bp.is_file() else ""
    base, known = parse_baseline(text), names_of(text)
    if known != names:
        found, compared = shift(base, now)
        for line in found:
            print(line)
        of = f"names {known[0]} at the profile {known[1]}" if known else "does not name its way of counting and its profile"
        print(f"error: not judged: the baseline {args.baseline} {of}, this measure is {names[0]} at the profile {names[1]}; "
              f"{compared} files set side by side above" + ("" if compared else " (compared nothing)"), file=sys.stderr)
        return 1
    errors, notes, compared = compare(now, base)
    if args.lines:
        for name in missing(now, base):
            if source_is_there(name):
                errors.append(f"{name}: in the baseline and not in the line list, and its source is still there")
            else:
                notes.append(f"{name}: in the baseline, its source is gone: record the list with --write")
    for n in notes:
        print(f"note: {n}")
    for e in errors:
        print(f"error: {e}", file=sys.stderr)
    if "TOTAL" in now:
        print(f"compared: files {compared}, total {pct(*now['TOTAL']):.2f}%"
              + (f" (baseline {pct(*base['TOTAL']):.2f}%)" if "TOTAL" in base else ""))
    return 1 if errors else 0


if __name__ == "__main__":
    sys.exit(main())
