"""Adds the parts of the release run up: python3 release.py <directory>. Red if a part or a start is missing, a pair was
missed, a run never touched the floor, or the rows "down, 2.2 m/s, clock 0" are not what the ladder gave (before22.txt)."""
import collections
import pathlib
import re
import sys

here = pathlib.Path(sys.argv[1])
before = (pathlib.Path(__file__).parent / "before22.txt").read_text(encoding="utf-8").splitlines()
CALCULATED = {"across, one pull": 3.46, "to and fro 0.67 m": 2.67, "to and fro 0.90 m": 2.72, "to and fro 1.80 m": 4.20, "to and fro 3.08 m": 4.20}
PULLS = ["down, let go at 0.43 m", "down, let go at 0.49 m", "down, let go at the fastest", "slanting, let go at 0.43 m",
         "slanting, let go at 0.49 m", "slanting, let go at the fastest", "up, let go at the fastest", *CALCULATED,
         "goal jumps 2.1 m, not possible on the page"]
EXTRA = PULLS[-1]
THROWN = ["up", "up and one axis", "up and both axes", "one axis", "both axes level"]
number = r"(-?[\d.]+)"
bad, said, verdict = 0, set(), {}


def three(values):
    v = sorted(values)
    return f"{v[0]:.3f} / {v[len(v) // 2]:.3f} / {v[-1]:.3f}"


for body in ("whole", "band"):
    rows, missed, ran, touched, never, loose = {}, [], 0, 0, collections.Counter(), []
    released = collections.defaultdict(list)
    parts = sorted(here.glob(f"{body}-*.txt"))
    for part in parts:
        for line in part.read_text(encoding="utf-8").splitlines():
            if line.startswith(("LINE ", "BITS ")):
                said.add(f"{part.stem} {line}")
            if m := re.match(r"LINE (.+): runs (\d+) with a particle loose (\d+) with more than 2 loose (\d+) most loose (\d+) loose at the end (\d+)$", line):
                new, old = [int(n) for n in m.groups()[1:]], rows.get(m[1], [0] * 5)
                rows[m[1]] = [a + b for a, b in zip(old[:3], new[:3])] + [max(old[3], new[3]), old[4] + new[4]]
            elif m := re.match(r"(?:ladder|pull) .+: runs (\d+), of them touching (\d+), steps \d+$", line):
                ran, touched = ran + int(m[1]), touched + int(m[2])
            elif m := re.match(r"pairs missed (\d+)", line):
                missed.append(int(m[1]))
            elif m := re.match(r"NEVER (.+), start \d+", line):
                never[m[1]] += 1
            elif line.startswith("LOOSE "):
                loose.append(line)
            elif line.startswith("RELEASE "):
                m = re.match(rf"RELEASE (.+), form (.+), start (\d+): middle {number} {number} {number} m/s at height {number} m, after the cut {number} {number} {number}; cut (\w+), particles changed (\d+) by at most {number}; spread of the speeds {number} \(largest {number}\) before and {number} \({number}\) after; loose (\d+); radius now and after 3, 6, 12 steps without the cut \[(.+)\] and with it \[(.+)\] m$", line)
                assert m, line
                g = m.groups()
                released[g[0], g[1]].append({"u": [float(c) for c in g[3:6]], "high": float(g[6]), "acted": g[10] == "acted", "n": int(g[11]), "by": float(g[12]), "spread": [float(c) for c in g[13:17]], "loose": int(g[17]), "shape": [[float(c) for c in s.split(", ")] for s in g[18:20]]})
    print(f"BODY {body}: parts {len(parts)}, runs {ran}, of them touching the floor {touched}, pairs missed {missed}")
    if len(parts) != 5 or missed != [0] * 5 or touched != ran or ran == 0:
        bad += 1
        print("  INCOMPLETE")
    settings = [("none", 0)] + [(t, c) for t in ("above", "any side") for c in range(8)]
    for d in THROWN:
        of = {(h, t, c): rows.get(f"ladder {h} m, {d}, 2.2 m/s, taps {t}, clock {c}", [0] * 5) for h in ("0.43", "0.49") for t, c in settings}
        if any(v[0] != 20 for v in of.values()):
            bad += 1
            print(f"  INCOMPLETE {d}")
        fails = sum(v[2] + v[4] for v in of.values())
        for form in ("each particle", "the middle"):
            verdict[body, form, f"thrown {d}"] = fails == 0
        w = max(of, key=lambda k: (of[k][2], of[k][3], of[k][1]))
        print(f"  THROWN {d}, 2.2 m/s: runs {sum(v[0] for v in of.values())} loose {sum(v[1] for v in of.values())} over 2 {sum(v[2] for v in of.values())} at the end {sum(v[4] for v in of.values())} most {max(v[3] for v in of.values())}; {'FAILS' if fails else 'HOLDS'}; worst {w}: {of[w]}")
    for row in PULLS:
        for form in ("each particle", "the middle"):
            r = released[row, form]
            if len(r) + never[row] != 20:
                bad += 1
                print(f"  INCOMPLETE {row}, {form}: {len(r)} starts")
            if not r:
                print(f"  PULL {row}, form {form}: NEVER REACHED by the pulls tried")
                verdict[body, form, row] = None
                continue
            if row.startswith("slanting"):
                print("  the goal goes 2.12 m/s down and 2.12 across, 3.0 in all: the page limits the speed of the goal, not each axis")
            along = [abs(e["u"][1]) if row.startswith(("down", "slanting", "up")) else abs(e["u"][0]) for e in r]
            told = f"; calculated {CALCULATED[row]:.2f}, apart by at most {max(abs(a - CALCULATED[row]) for a in along):.3f}" if row in CALCULATED else ""
            print(f"  PULL {row}, form {form}: starts {len(r)}, not reached in {20 - len(r)}; middle at letting go, before the cut, smallest / middle / largest {three(along)} m/s{told}; height {three([e['high'] for e in r])} m; across {three([abs(e['u'][0]) for e in r])}, up or down {three([e['u'][1] for e in r])}")
            print(f"    cut acted in {sum(e['acted'] for e in r)} starts, on {three([e['n'] for e in r])} particles, by at most {three([e['by'] for e in r])} m/s; spread of the speeds before {three([e['spread'][0] for e in r])} (largest {three([e['spread'][1] for e in r])}), after {three([e['spread'][2] for e in r])} ({three([e['spread'][3] for e in r])}); loose at letting go {max(e['loose'] for e in r)}")
            print("    radius against letting go, after 3, 6, 12 steps, middle start: without the cut " + " ".join(f"{sorted(e['shape'][0][k] / e['shape'][0][0] for e in r)[len(r) // 2]:.3f}" for k in (1, 2, 3)) + ", with it " + " ".join(f"{sorted(e['shape'][1][k] / e['shape'][1][0] for e in r)[len(r) // 2]:.3f}" for k in (1, 2, 3)))
            fails = 0
            for acted in ("cut acted", "cut idle"):
                of = {(t, c): rows[k] for t, c in settings if (k := f"pull {row}, form {form}, {acted}, taps {t}, clock {c}") in rows}
                starts = sum(e["acted"] == (acted == "cut acted") for e in r)
                if len(of) != (17 if starts else 0) or any(v[0] != starts for v in of.values()):
                    bad += 1
                    print(f"  INCOMPLETE {row}, {form}, {acted}")
                if not of:
                    continue
                f = sum(v[2] + v[4] for v in of.values())
                fails += f
                w = max(of, key=lambda k: (of[k][2], of[k][3], of[k][1]))
                print(f"    {acted}: runs {sum(v[0] for v in of.values())} loose {sum(v[1] for v in of.values())} over 2 {sum(v[2] for v in of.values())} at the end {sum(v[4] for v in of.values())} most {max(v[3] for v in of.values())}; {'FAILS' if f else 'HOLDS'}; worst {w}: {of[w]}")
            verdict[body, form, row] = fails == 0
    print("\n".join("  " + line for line in loose))
for form in ("each particle", "the middle"):
    of = {k: v for k, v in verdict.items() if k[1] == form and k[2] != EXTRA}
    fails = [f"{k[0]}: {k[2]}" for k, v in of.items() if v is False]
    print(f"FORM {form}: {len(of)} rows, {sum(v is None for v in of.values())} never reached, {len(fails)} fail; {'FAILS' if fails else 'HOLDS in the rows reached'} {fails}")
other = [line for line in before if line not in said]
print(f"DOWN 2.2, CLOCK 0, AGAINST THE LADDER: {len(before)} lines compared, {len(other)} differ")
print("\n".join("  " + line for line in other[:20]))
sys.exit(1 if bad or other or len(before) != 160 else 0)
