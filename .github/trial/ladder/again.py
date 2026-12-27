"""Runs of an earlier output made again with every particle's place kept: python3 again.py <runs.jsonl> <pull> <start> <expected>
All runs of the rows that decide which break, and of each such row three that do not: without taps, the nearest clock with
the same taps, and with the other kind of taps. Red if the number that break is not the expected one, or a line differs."""
import json
import pathlib
import sys
import time
from concurrent.futures import ThreadPoolExecutor

from kept import fails, film, row_of, settings
from rows import DECIDING, too_high

file, pull, start, expected = pathlib.Path(sys.argv[1]), int(sys.argv[2]), int(sys.argv[3]), int(sys.argv[4])
picks = pathlib.Path(f"picks/{pull}-band.txt").read_text(encoding="utf-8").strip()
began, rows = time.monotonic(), {}
for line in file.read_text(encoding="utf-8").splitlines():
    r = json.loads(line)
    assert (r["pull"], r["start"], r["body"]) == (pull, start, "band"), line[:200]
    if "never" not in r and row_of(r["scene"]) in DECIDING and not too_high(row_of(r["scene"]), r["top"]):
        rows.setdefault(row_of(r["scene"]), []).append((r, line))
wanted, broken = [], 0
for name, runs in rows.items():
    bad, whole = [w for w in runs if fails(w[0])], [w for w in runs if not fails(w[0])]
    broken += len(bad)
    if not bad:
        continue
    kind, clock = settings(bad[0][0]["scene"])
    beside = {}
    for r, line in sorted(whole, key=lambda w: abs(settings(w[0]["scene"])[1] - clock)):
        beside.setdefault(settings(r["scene"])[0], line)
    print(f"ROW {name}: {len(bad)} of {len(runs)} runs break, beside them {len(beside)} that do not ({', '.join(beside)})")
    wanted += [line for _, line in bad] + list(beside.values())
assert broken == expected, f"{broken} runs break, not {expected}"
with ThreadPoolExecutor(4) as four:
    sizes = list(four.map(lambda line: film(pull, picks, start, line), wanted))
print(f"KEPT {len(sizes)} runs with their places, {broken} of them break, {sum(sizes) / 1e6:.0f} MB, each the same line as before")
print(f"SPENT in all {time.monotonic() - began:.0f} s")
