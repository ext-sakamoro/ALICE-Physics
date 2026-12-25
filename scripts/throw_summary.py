#!/usr/bin/env python3
# Temporary: how far the body reaches and slides after it is let go with a level speed.
# usage: throw_summary.py <log> <places> <starts>
import math
import pathlib
import re
import struct
import sys

log, places, starts = pathlib.Path(sys.argv[1]), pathlib.Path(sys.argv[2]), int(sys.argv[3])
COUNT, SPREAD = 250, 41.5
red, rows = [], {}


def middle(values):
    values = sorted(values)
    half = len(values) // 2
    return values[half] if len(values) % 2 else (values[half - 1] + values[half]) / 2


def verdict(torn, runs):
    """The fall limit: at most 1 torn start of 100, in it at most 2 particles, 3 steps in all."""
    if not torn:
        return "no torn fall"
    if len(torn) > 1 or any(len(t) > 3 or max(p for _, _, p in t) > 2 for t in torn):
        return "OVER the fall limit"
    return "within the fall limit" if runs >= 100 else f"1 torn fall of {runs}, small enough; 1 of 100 is not decided by {runs}"


assert verdict([], 20) == "no torn fall" and verdict([[(9, 2, 1)]], 100) == "within the fall limit"
assert verdict([[(9, 2, 1)]], 20).startswith("1 torn fall") and verdict([[(9, 2, 3)]], 20).startswith("OVER")
assert verdict([[(9, 2, 1)]] * 2, 200).startswith("OVER") and verdict([[(k, 2, 1) for k in range(4)]], 100).startswith("OVER")

for line in log.read_text(encoding="utf-8").splitlines():
    if line.startswith("RED"):
        red.append(line)
    if not line.startswith("THROW "):
        continue
    _, arm, band, seed = line.split()[:4]
    number = lambda key: float(re.search(rf" {key} (-?[\d.]+)", line)[1])
    pair = lambda key: (lambda w: (float(w[1]), int(w[2])))(re.search(rf" {key} (-?[\d.]+) (\d+)", line))
    steps = [int(n) for n in re.findall(r"\d+", re.search(r"torn_steps \[(.*?)\] ", line)[1])]
    sizes = [(int(a), int(b)) for a, b in re.findall(r"\((\d+), (\d+)\)", re.search(r"torn_sizes \[(.*?)\] let_go", line)[1])]
    r = {key: number(key) for key in ("pull_way_cm", "pull_most", "pull_reach_cm", "speed_then", "slide_cm", "flight_cm", "gone_cm")}
    r |= {key: pair(key) for key in ("ahead_cm", "behind_cm", "aside_cm")}
    held, gone, touch = (int(number(k)) for k in ("held", "gone", "touch"))
    still = re.search(r" rest (?:Some\((\d+)\)|None)", line)[1]
    torn = [(t, *s) for t, s in zip(steps, sizes)]
    r |= {
        "pull_steps": gone - held,
        "reached": " reached true " in line,
        "floor": " floor_then true " in line,
        "touch": touch - gone + 1,
        "rest": still and int(still),
        "before": [x for x in torn if x[0] < held],
        "pull": [x for x in torn if held <= x[0] < gone],
        "fall": [x for x in torn if x[0] >= gone],
    }
    rows.setdefault((arm, band), {})[seed] = r
    name = f"throw-{arm}-{band}-{seed}"
    if len(sizes) != len(steps):
        red.append(f"{name}: torn steps and sizes")
    # again from the kept places and lines
    dx, dz = (float(v) for v in re.search(r" dir \[(.*?)\]", line)[1].split(","))
    kept, lines = (places / f"{name}.f32").read_bytes(), (places / f"{name}.f64").read_bytes()
    lines = list(struct.iter_unpack("<14d", lines))
    if len(kept) != 12 * COUNT * len(lines):
        red.append(f"{name}: places of {len(kept) // (12 * COUNT)} steps, lines of {len(lines)}")
        continue
    down = next(t for t in range(gone, len(lines)) if lines[t][11] == 1.0)
    last = max(gone + int(still) if still else len(lines) - 1, down)
    # two numbers more, from the places alone: the farthest centre from the middle of the same step,
    # and the farthest one along the throw from the middle at the release
    p = struct.unpack_from(f"<{3 * COUNT}f", kept, 12 * COUNT * (gone - 1))
    left = (math.fsum(p[0::3]) / COUNT, math.fsum(p[2::3]) / COUNT)
    spread, room = (-1.0, 0), (-1.0, 0)
    begin, best, ends = None, [(-1.0, 0)] * 3, None
    for step, k in enumerate(range(down, last + 1)):
        p = struct.unpack_from(f"<{3 * COUNT}f", kept, 12 * COUNT * k)
        now = (math.fsum(p[0::3]) / COUNT, math.fsum(p[2::3]) / COUNT)
        begin, ends = begin or now, now
        ways = [((x - begin[0]) * dx + (z - begin[1]) * dz, (z - begin[1]) * dx - (x - begin[0]) * dz) for x, z in zip(p[0::3], p[2::3])]
        spread = max(spread, (max(math.hypot(x - now[0], z - now[1]) for x, z in zip(p[0::3], p[2::3])), step), key=lambda s: s[0])
        room = max(room, (max((x - left[0]) * dx + (z - left[1]) * dz for x, z in zip(p[0::3], p[2::3])), step), key=lambda s: s[0])
        here = (max(w[0] for w in ways), -min(w[0] for w in ways), max(abs(w[1]) for w in ways))
        best = [(n, step) if n > b[0] else b for n, b in zip(here, best)]
    r |= {"spread": spread, "room": room}
    speed = math.hypot(lines[down][8], lines[down][10])
    found = [b[0] for b in best] + [math.dist(begin, ends), speed * 100]
    said = [r["ahead_cm"][0], r["behind_cm"][0], r["aside_cm"][0], r["slide_cm"], r["speed_then"] * 100]
    if down != touch or any(abs(a - b) > 0.01 for a, b in zip(found, said)):
        red.append(f"{name}: {said} at {touch} against {found} at {down} from the places")

if set(rows) != {(a, b) for a in ("1.5", "3.0", "stretched") for b in "AB"} or any(len(r) != starts for r in rows.values()):
    red.append(f"runs { {k: len(r) for k, r in rows.items()} }")
span = lambda values, form=".2f": f"{min(values):{form}} / {middle(values):{form}} / {max(values):{form}}"
for (arm, band), runs in sorted(rows.items()):
    all_ = list(runs.values())
    print(f"THROW {arm} {band}: least / median / largest of {len(all_)} starts")
    if arm == "stretched":
        late = [s for s, r in runs.items() if not r["reached"]]
        print(f"  hand: let go after {span([r['pull_steps'] for r in all_], '.0f')} steps, {span([r['pull_way_cm'] for r in all_])} cm on, largest pull {span([r['pull_most'] for r in all_])} m/s2, 3.0 m/s not reached in {len(late)} {late or ''}")
        print(f"  hand: longest reach {span([r['pull_reach_cm'] for r in all_])} cm, torn in {sum(bool(r['pull']) for r in all_)} { {s: r['pull'] for s, r in runs.items() if r['pull']} or ''}")
    print(f"  let go at {span([r['gone_cm'] for r in all_])} cm, still on the floor then in {sum(r['floor'] for r in all_)}")
    print(f"  touching {span([r['touch'] for r in all_], '.0f')} steps after, {span([r['flight_cm'] for r in all_])} cm on, level speed {span([r['speed_then'] for r in all_], '.3f')} m/s")
    ways = (
        ("spread", "from the middle of the same step"),
        ("ahead_cm", "along the throw from the middle at touching"),
        ("behind_cm", "against it"),
        ("aside_cm", "across"),
        ("room", "along the throw from the middle at the release"),
    )
    for key, name in ways:
        most = max(runs, key=lambda s: runs[s][key][0])
        # 41.5 cm is a spread about the middle, so it is held against that number alone
        far = f", over 41.5 cm in {sum(r[key][0] > SPREAD for r in all_)}" if key == "spread" else ""
        print(f"  farthest centre {name} {span([r[key][0] for r in all_])} cm (largest: start {most}, {runs[most][key][1]} steps after touching){far}")
    print(f"  slide from touching to rest {span([r['slide_cm'] for r in all_])} cm, against speed / 10: {span([r['slide_cm'] / (10 * r['speed_then']) for r in all_])}")
    rest = [r["rest"] for r in all_ if r["rest"] is not None]
    print(f"  at rest {span(rest, '.0f') if rest else '-'} steps after the release, not within 5 s in {len(all_) - len(rest)}")
    torn = {s: r["fall"] for s, r in runs.items() if r["fall"]}
    print(f"  torn before {sum(bool(r['before']) for r in all_)}; after the release {torn or 'none'}: {verdict(list(torn.values()), len(all_))}")
print("SUMMARY", "NOT TO BE READ: " + "; ".join(red) if red else "checks held")
sys.exit(bool(red))
