#!/usr/bin/env python3
# Temporary: how wide the body gets after it is let go from four heights.
# usage: raise_summary.py <log> <places> <starts>
import math
import pathlib
import re
import struct
import sys

log, places, starts = pathlib.Path(sys.argv[1]), pathlib.Path(sys.argv[2]), int(sys.argv[3])
COUNT = 250
red, rows, bodies = [], {}, {}
for line in log.read_text(encoding="utf-8").splitlines():
    if line.startswith("RED"):
        red.append(line)
    if line.startswith("RAISE "):
        _, goal, band, seed = line.split()[:4]
        pair = lambda key: (lambda w: (float(w[1]), int(w[2])))(re.search(rf" {key} ([\d.]+) (\d+)", line))
        gone = int(re.search(r" gone (\d+)", line)[1])
        still = re.search(r" rest (?:Some\((\d+)\)|None)", line)[1]
        torn = [int(n) for n in re.findall(r"\d+", re.search(r"torn_steps \[(.*?)\]", line)[1])]
        rows.setdefault((int(goal), band), {})[seed] = {
            "width": pair("width_cm"),
            "from the middle": pair("from_middle_cm"),
            "from the place of release": pair("from_release_cm"),
            "gone": float(re.search(r" gone_cm ([\d.]+)", line)[1]),
            "way": float(re.search(r" way_cm ([\d.]+)", line)[1]),
            "rest": still and int(still),
            "torn": torn,
        }
        # the same three numbers again, from the kept places
        name = f"raise-{goal}-{band}-{seed}"
        kept = (places / f"{name}.f32").read_bytes()
        size = 12 * COUNT
        last = gone + int(still) + 1 if still else len(kept) // size
        best = [(-1.0, 0)] * 3
        release = None
        for step, k in enumerate(range(gone - 1, last)):
            p = struct.unpack(f"<{3 * COUNT}f", kept[k * size : (k + 1) * size])
            at = list(zip(p[0::3], p[2::3]))
            middle = (math.fsum(x for x, _ in at) / COUNT, math.fsum(z for _, z in at) / COUNT)
            release = release or middle
            # the two particles of the largest width are corners of the hull: the farthest in some direction
            ends = set()
            for turn in range(360):
                c, s = math.cos(math.pi * turn / 360), math.sin(math.pi * turn / 360)
                ends.add(max(at, key=lambda q: q[0] * c + q[1] * s))
                ends.add(min(at, key=lambda q: q[0] * c + q[1] * s))
            now = (
                max(math.dist(a, b) for a in ends for b in ends),
                max(math.dist(a, middle) for a in at),
                max(math.dist(a, release) for a in at),
            )
            best = [(n, step) if n > b[0] else b for n, b in zip(now, best)]
        said = [rows[int(goal), band][seed][k][0] for k in ("width", "from the middle", "from the place of release")]
        if any(abs(a[0] - b) > 0.002 for a, b in zip(best, said)):
            red.append(f"{name}: {said} against {best} from the places")
        bodies[goal, band, seed] = kept

wanted = {(g, b) for g in (20, 30, 40, 60) for b in "AB"}
if set(rows) != wanted or any(len(r) != starts for r in rows.values()):
    red.append(f"runs { {k: len(r) for k, r in rows.items()} }")


def middle(values):
    values = sorted(values)
    half = len(values) // 2
    return values[half] if len(values) % 2 else (values[half - 1] + values[half]) / 2


for (goal, band), runs in sorted(rows.items()):
    gone = [r["gone"] for r in runs.values()]
    never = [s for s, r in runs.items() if r["rest"] is None]
    torn = {s: r["torn"] for s, r in runs.items() if r["torn"]}
    line = f"HEIGHT 0.{goal} m {band}: let go at {min(gone):.2f} to {max(gone):.2f} cm, torn {len(torn)} of {len(runs)} {torn or ''}"
    print(line, f"way of the middle at most {max(r['way'] for r in runs.values()):.2f} cm, not at rest in 5 s {never}")
    for key in ("width", "from the middle", "from the place of release"):
        most = max(runs, key=lambda s: runs[s][key][0])
        value, step = runs[most][key]
        steps = [r[key][1] for r in runs.values()]
        print(
            f"  {key}: median {middle([r[key][0] for r in runs.values()]):.2f} cm, largest {value:.2f} cm"
            f" (start {most}, {step} steps after the release), over all starts at steps {min(steps)} to {max(steps)}"
        )
same = sum(bodies.get((g, "A", s)) == kept for (g, b, s), kept in bodies.items() if b == "B")
print(f"BANDS the same places in {same} of {len(bodies) // 2} pairs")
print("SUMMARY", "NOT TO BE READ: " + "; ".join(red) if red else "checks held")
sys.exit(bool(red))
