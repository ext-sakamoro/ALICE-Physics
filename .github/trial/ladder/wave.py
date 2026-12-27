"""Some starts of one pull, body "band", the rows that decide, each row by itself on one of four cores:
python3 wave.py <pull> <start>.. ; then the places of runs that break and of one start that does not are kept."""
import json
import pathlib
import sys
import time
from concurrent.futures import ThreadPoolExecutor

from kept import fails, film, ladder, settings
from rows import DECIDING, too_high

pull, starts = sys.argv[1], [int(s) for s in sys.argv[2:]]
picks = pathlib.Path(f"picks/{pull}-band.txt").read_text(encoding="utf-8").strip()
began = time.monotonic()


def row(task):
    start, n = task
    at = time.monotonic()
    lines = ladder(pathlib.Path("out") / f"{pull}-band-{start:02}-{n:02}", pull, picks, start, DECIDING[n])
    assert len(lines) in (1, 17), (task, len(lines))
    return start, n, lines, time.monotonic() - at


with ThreadPoolExecutor(4) as four:
    rows = list(four.map(row, [(s, n) for s in starts for n in range(len(DECIDING))]))
    print(f"SPENT pull {pull} starts {starts}: {time.monotonic() - began:.0f} s for {len(rows)} rows, four at a time; one row {min(r[3] for r in rows):.0f} to {max(r[3] for r in rows):.0f} s")
    wanted, still = [], None
    for s in starts:
        found = [(DECIDING[n], json.loads(line), line) for start, n, lines, _ in rows if start == s for line in lines if "never" not in json.loads(line)]
        bad = {}
        for name, r, line in found:
            if fails(r) and not too_high(name, r["top"]):
                bad.setdefault((name, settings(r["scene"])[0]), line)
        # of a start that breaks the first run of every row and kind of taps that does; of the first start that does
        # not, every row without taps
        if bad:
            wanted += [(s, line) for line in bad.values()]
        elif still is None:
            still = s
            wanted += [(s, line) for _, r, line in found if settings(r["scene"])[0] == "none"]
    sizes = list(four.map(lambda w: film(pull, picks, *w), wanted))
print(f"KEPT {len(sizes)} runs with their places, {sum(sizes) / 1e6:.0f} MB, each the same line as before")
print(f"SPENT in all {time.monotonic() - began:.0f} s")
