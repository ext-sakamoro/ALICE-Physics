"""Some starts of one pull, body "band", the rows that decide, each row by itself on one of four cores:
python3 wave.py <pull> <start>.. ; then the places of runs that break and of one start that does not are kept."""
import json
import pathlib
import re
import subprocess
import sys
import time
from concurrent.futures import ThreadPoolExecutor

from rows import DECIDING, too_high

pull, starts = sys.argv[1], [int(s) for s in sys.argv[2:]]
picks = pathlib.Path(f"picks/{pull}-band.txt").read_text(encoding="utf-8").strip()
out, films = pathlib.Path("out"), pathlib.Path("films")
began = time.monotonic()


def ladder(to, start, *rest):
    """The program for one row, or for one run whose places are kept; its lines go beside its output."""
    done = subprocess.run(["./ladder", f"{start}-{start}", "band", str(to), "bare", picks, *rest, "--pull", pull, "--brake", "off"], check=False, capture_output=True, text=True)
    to.mkdir(parents=True, exist_ok=True)
    (to / "said.txt").write_text(done.stdout + done.stderr, encoding="utf-8")
    for word in ("WAY pull " + pull + " brake off", "PLANT start", "FALLS start", "pairs missed 0\n"):
        assert done.returncode == 0 and word in done.stdout, f"{to}: rc {done.returncode}, looked for {word!r}\n{done.stderr[-600:]}"
    return (to / "runs.jsonl").read_text(encoding="utf-8").splitlines()


def row(task):
    start, n = task
    at = time.monotonic()
    lines = ladder(out / f"{pull}-band-{start:02}-{n:02}", start, DECIDING[n])
    assert len(lines) in (1, 17), (task, len(lines))
    return start, n, lines, time.monotonic() - at


def fails(r):
    return bool(r["broken"] or r["outside"] or r["over"] or r["end"])


def film(task):
    start, line = task
    scene = json.loads(line)["scene"]
    to = films / f"{pull}-band-{start:02}" / re.sub(r"[^a-z0-9.]+", "-", scene.lower())
    again = ladder(to, start, "film", scene)
    assert again == [line], f"{scene}: the run with its places kept is another one"
    return sum(f.stat().st_size for f in to.glob("*.f32"))


with ThreadPoolExecutor(4) as four:
    rows = list(four.map(row, [(s, n) for s in starts for n in range(len(DECIDING))]))
    print(f"SPENT pull {pull} starts {starts}: {time.monotonic() - began:.0f} s for {len(rows)} rows, four at a time; one row {min(r[3] for r in rows):.0f} to {max(r[3] for r in rows):.0f} s")
    wanted, still = [], None
    for s in starts:
        found = [(DECIDING[n], json.loads(line), line) for start, n, lines, _ in rows if start == s for line in lines if "never" not in json.loads(line)]
        bad = {}
        for name, r, line in found:
            if fails(r) and not too_high(name, r["top"]):
                bad.setdefault((name, re.search(r"taps (none|above|any side)", r["scene"])[1]), line)
        # of a start that breaks the first run of every row and kind of taps that does; of the first start that does
        # not, every row without taps
        if bad:
            wanted += [(s, line) for line in bad.values()]
        elif still is None:
            still = s
            wanted += [(s, line) for _, r, line in found if "taps none" in r["scene"]]
    kept = list(four.map(film, wanted))
print(f"KEPT {len(kept)} runs with their places, {sum(kept) / 1e6:.0f} MB, each the same line as before")
print(f"SPENT in all {time.monotonic() - began:.0f} s")
