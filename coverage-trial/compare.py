"""Hold three measurements of the same test targets against each other, line by line.

merged  one run of all targets at opt-level 0, reported once (the way the weekly job measures)
parts0  the same targets at opt-level 0 in two parts, each target reported alone
parts2  the same two parts at the profile ci-test

The summary table of the merged run is printed beside the counts of its lcov lines, for reading only: the line-coverage
ratchet reads that table.

usage: compare.py <merged.lcov> <merged summary> <targets.txt> <parts0 dir> <parts2 dir>
"""
import json
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "scripts"))
import line_coverage_ratchet as ratchet  # noqa: E402
import mutants_covmap as cm  # noqa: E402
import mutants_select_groups as sg  # noqa: E402


def join(directory, union):
    """{file: (instrumented lines, executed lines)} over the parts; every target of the union in exactly one."""
    parts = [json.loads(p.read_text(encoding="utf-8")) for p in sorted(Path(directory).glob("*.json"))]
    sg.merge(parts, union)
    out = {}
    for part in parts:
        for name, entry in part["targets"].items():
            assert entry["line_sets"], f"{name}: no line set"
            for f, (seen, hit) in entry["line_sets"].items():
                a, b = out.setdefault(f, (set(), set()))
                a |= cm.from_ranges(seen)
                b |= cm.from_ranges(hit)
    return out


def whole(lcov):
    got = cm.files_of(Path(lcov).read_text(encoding="utf-8"), str(ROOT))
    return {f: (cm.from_ranges(r), cm.from_ranges(got["hits"].get(f, ""))) for f, r in got["lines"].items()}


def compare(title, one, other, sources):
    """Print every line that is in one measurement and not in the other; the number of files that differ."""
    names = sorted(set(one) | set(other))
    differ = {"instrumented": 0, "executed": 0}
    lines = {"instrumented": [0, 0], "executed": [0, 0]}
    for f in names:
        for k, kind in enumerate(differ):
            a, b = one.get(f, (set(), set()))[k], other.get(f, (set(), set()))[k]
            lines[kind][0] += len(a)
            lines[kind][1] += len(b)
            if a == b:
                continue
            differ[kind] += 1
            for what, gone in (("only in the first", a - b), ("only in the second", b - a)):
                if gone:
                    print(f"{title}: {f}: {kind}, {what}: {len(gone)} line(s): {cm.to_ranges(gone)}")
                    for n in sorted(gone)[:6]:
                        text = sources(f)
                        print(f"    {n}: {text[n - 1].strip()[:110] if n <= len(text) else '(past the end)'}")
    print(f"RESULT {title}: {len(names)} files compared; instrumented lines {lines['instrumented']}, "
          f"{differ['instrumented']} files differ; executed lines {lines['executed']}, {differ['executed']} files differ")
    return len(names), sum(differ.values())


def beside_the_table(table, lines):
    """Print, per file, the table's (lines, missed) beside the lcov lines of the same run; nothing here is red."""
    same, missing, unnamed = 0, set(lines), []
    total = [0, 0]
    for name, (n, missed) in sorted(table.items()):
        if name == "TOTAL":
            continue
        f = next((c for c in (name, f"src/{name}") if c in lines), None)
        if f is None:
            unnamed.append(f"{name} ({n}, {missed})")
            continue
        missing.discard(f)
        seen, hit = lines[f]
        mine = (len(seen), len(seen - hit))
        total = [total[0] + mine[0], total[1] + mine[1]]
        same += mine == (n, missed)
        print(f"TABLE {'same  ' if mine == (n, missed) else 'differs'} {f}: table lines {n}, missed {missed}; lcov lines {mine[0]}, missed {mine[1]}")
    print(f"RESULT table / lcov of the whole run: {same} files the same, {len(set(lines) - missing) - same} differ, "
          f"only in the table: {unnamed}, only in the lcov: {sorted(missing)}; TOTAL of the table {table.get('TOTAL')}, "
          f"of the lcov lines {tuple(total)}")


def main():
    lcov, summary, targets, zero, two = sys.argv[1:]
    union = Path(targets).read_text(encoding="utf-8").split()
    cache = {}

    def sources(f):
        if f not in cache:
            cache[f] = (ROOT / f).read_text(encoding="utf-8").splitlines()
        return cache[f]
    print("commit", subprocess.run(["git", "rev-parse", "HEAD"], cwd=ROOT, capture_output=True, text=True, check=True).stdout.strip())
    merged = whole(lcov)
    beside_the_table(ratchet.parse_summary(Path(summary).read_text(encoding="utf-8")), merged)
    parts0 = join(zero, union)
    red = False
    for title, one, other in (("merged / parts, opt-level 0", merged, parts0),
                              ("parts, opt-level 0 / ci-test", parts0, join(two, union))):
        files, bad = compare(title, one, other, sources)
        if not files or not any(b for _, b in one.values()):
            print(f"{title}: compared nothing")
        red |= bool(bad) or not files or not any(b for _, b in one.values())
    return 1 if red else 0


if __name__ == "__main__":
    sys.exit(main())
