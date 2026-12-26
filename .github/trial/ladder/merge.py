"""Adds the parts of the ladder up: python3 merge.py <directory>. Red if a part, a start or a row is missing, a pair was
missed, a run never touched the floor, or clock 0 is not what the ladder before gave (before.txt), line for line."""
import collections
import pathlib
import re
import sys

here = pathlib.Path(sys.argv[1])
before = (pathlib.Path(__file__).parent / "before.txt").read_text(encoding="utf-8").splitlines()
bad = 0
said = set()
SPEEDS = ["1.8", "2.0", "2.2", "2.4", "2.6", "2.8", "3.0"]
for body in ("whole", "band"):
    parts = sorted(here.glob(f"{body}-*.txt"))
    rows, missed, steps, ran, touched = {}, [], 0, 0, 0
    for part in parts:
        for line in part.read_text(encoding="utf-8").splitlines():
            if line.startswith(("LINE ", "BITS ")):
                said.add(f"{part.stem} " + line.replace(", clock 0", "", 1))
            if m := re.match(r"LINE ladder (\S+) m, (.+), (\S+) m/s, taps (.+), clock (\d): runs (\d+) with a particle loose (\d+) with more than 2 loose (\d+) most loose (\d+) loose at the end (\d+)", line):
                key, new = m.groups()[:5], [int(n) for n in m.groups()[5:]]
                old = rows.get(key, [0, 0, 0, 0, 0])
                rows[key] = [a + b for a, b in zip(old[:3], new[:3])] + [max(old[3], new[3]), old[4] + new[4]]
            elif m := re.match(r"ladder .+: runs (\d+), of them touching (\d+), steps (\d+)$", line):
                ran, touched, steps = ran + int(m[1]), touched + int(m[2]), steps + int(m[3])
            elif m := re.match(r"pairs missed (\d+)", line):
                missed.append(int(m[1]))
    print(f"BODY {body}: parts {len(parts)}, rows {len(rows)}, starts per row {sorted({v[0] for v in rows.values()})}, runs {ran}, of them touching the floor {touched}, steps {steps}, pairs missed {missed}")
    if len(parts) != 5 or missed != [0] * 5 or len(rows) != 696 or any(v[0] != 20 for v in rows.values()) or ran != 13920 or touched != ran or steps == 0:
        bad += 1
        print("  INCOMPLETE")
    for taps in ("none", "taps"):
        for speed in SPEEDS:
            of = {k: v for k, v in rows.items() if k[2] == speed and (k[3] == "none") == (taps == "none")}
            if not of:
                continue
            total = [sum(v[i] for v in of.values()) for i in (0, 1, 2, 4)]
            worst = max(of, key=lambda k: (of[k][2], of[k][3], of[k][1]))
            print(f"  STEP {speed} m/s, {taps}: runs {total[0]} loose {total[1]} over 2 {total[2]} at the end {total[3]} most {max(v[3] for v in of.values())}; {'HOLDS' if total[2] == total[3] == 0 else 'FAILS'}{', clean' if total[1] == 0 else ''}; worst row {', '.join(worst)}: {of[worst]}")
            if taps == "taps":
                for clock in "01234567":
                    c = [v for k, v in of.items() if k[4] == clock]
                    print(f"    clock {clock}: runs {sum(v[0] for v in c)} loose {sum(v[1] for v in c)} over 2 {sum(v[2] for v in c)} most {max((v[3] for v in c), default=0)} at the end {sum(v[4] for v in c)}")
    for k, v in rows.items():
        print(f"  ROW {', '.join(k)}: runs {v[0]} loose {v[1]} over 2 {v[2]} most {v[3]} at the end {v[4]}")
other = [line for line in before if line not in said]
print(f"CLOCK 0 AGAINST THE LADDER BEFORE: {len(before)} lines compared, {len(other)} differ")
print("\n".join("  " + line for line in other[:20]))
sys.exit(1 if bad or other or len(before) != 720 else 0)
