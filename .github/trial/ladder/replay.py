"""Reads the replay and the resting body: python3 replay.py <directory>. Red if a run that lost particles does not come out
as before (loose.txt), a line or a kept file is missing, a pair was missed, a share R does not follow from the kept
file, or two resting starts are the same. How many particles come away at rest is counted, not judged."""
import math
import pathlib
import re
import struct
import sys

here, starts = pathlib.Path(sys.argv[1]), range(21, 1821)
bad = []
lines = (here / "replay.txt").read_text(encoding="utf-8").splitlines()
want = (pathlib.Path(__file__).parent / "loose.txt").read_text(encoding="utf-8").splitlines()
missing = [w for w in want if w not in lines]
print(f"THE SAME RUNS: {len(want) - len(missing)} of {len(want)} lines as before")
if missing or len(want) != 5:
    bad.append(f"not the same runs: {missing}")
if "pairs missed 0" not in lines:
    bad.append("pairs missed")
heads = {k: sum(line.startswith(k + " ") for line in lines) for k in ("CASE", "EPISODE", "STAYS", "REST")}
if heads != dict.fromkeys(heads, 5):
    bad.append(f"lines {heads}")
# the taps to be told of: from two before the one after which the first came away to the last before the most were
named, tapped = {}, []
for line in lines:
    if m := re.match(r"EPISODE case (\d): first away after step \d+, \d+ steps after tap (\d+), .*; most away after step \d+, \d+ steps after tap (\d+), numbers \[(.*?)\]; any away", line):
        named[m[1]] = [int(n) for n in m[4].split(", ")]
        tapped += [(m[1], role, str(k)) for k in range(max(int(m[2]) - 2, 1), int(m[3]) + 1) for role in ("fails", "stays", "rest")]
if len(named) != 5 or len({t[0] for t in tapped}) != 5:
    bad.append(f"episodes {named} {tapped}")
for head in ("TAP", "R", "AWAY"):
    if sorted(m.groups() for line in lines if (m := re.match(head + r" case (\d) (\w+) tap (\d+)[ :]", line))) != sorted(tapped):
        bad.append(f"{head}: not the taps of the episodes")
if sorted(m.groups() for line in lines if (m := re.match(r"PARTICLE case (\d) (\w+) tap (\d+) number (\d+):", line))) != sorted((*of, str(n)) for of in tapped for n in named[of[0]]):
    bad.append("particles")


def shares(path, of):
    """R and R' of the three groups, from the kept state alone; the tap goes down through the middle"""
    d = struct.unpack("<2500d", path.read_bytes())
    x, v = ([d[o + 3 * i:o + 3 * i + 3] for i in range(250)] for o in (0, 750))
    m, fall = [sum(p[c] for p in x) / 250 for c in range(3)], -sum(p[1] for p in v) / 250
    e = [math.hypot(p[0] - m[0], p[2] - m[2]) for p in x]
    groups = [[i for i in of if e[i] < 0.13], [i for i in range(250) if i not in of and e[i] < 0.13 and any(math.dist(x[i], x[j]) < 0.106 and x[i][1] > x[j][1] for j in of)], [i for i in range(250) if e[i] < 0.13]]
    out = []
    for g in groups:
        w = {i: 2.6 * (1 - e[i] / 0.13) for i in g}
        out.append((len(g), [sum(min(w[i], max(0, -v[i][1] - off)) for i in g) / sum(w.values()) if g else None for off in (0, fall)]))
    return out


compared = 0
for line in lines:
    if m := re.match(r"R case (\d) (\w+) tap (\d+): named particles (\d+) of them, R (\S+) R' (\S+); neighbours nearer to the finger (\d+) of them, R (\S+) R' (\S+); all under the tap (\d+) of them, R (\S+) R' (\S+)$", line):
        for (n, got), (k, told) in zip(shares(here / "replay" / f"case{m[1]}-{m[2]}-tap{m[3]}.f64", named[m[1]]), ((int(m[4]), m.groups()[4:6]), (int(m[7]), m.groups()[7:9]), (int(m[10]), m.groups()[10:12]))):
            ok = n == k and all((a is None and b == "none") or (a is not None and b != "none" and abs(a - float(b)) <= 0.00051) for a, b in zip(got, told))
            compared += 1
            if not ok:
                bad.append(f"{line} / from the file {n} {got}")
print(f"SHARES compared with the kept files: {compared}")
if compared != 3 * len(tapped) or not compared:
    bad.append("shares not all compared")
for line in lines:
    if line.startswith(("CASE ", "EPISODE ", "TRIED ", "STAYS ", "REST ", "TAP ", "R ", "AWAY ", "PARTICLE ")):
        print(line)

form = re.compile(r"RESTING start (\d+): state (\w+) in (\d+) piece, (\d+) taps, at most (\d+) away at once, (\d+) at the end, steps with any away (\d+), highest middle (\S+) m at a tap$")
rest, other = {}, {}
for part in sorted(here.glob("resting-*.txt")):
    text = part.read_text(encoding="utf-8").splitlines()
    if "pairs missed 0" not in text:
        bad.append(f"{part.name}: pairs missed")
    for line in text:
        if m := form.match(line):
            (rest if part.name.startswith("resting-whole") else other)[int(m[1])] = m.groups()[1:]
if set(rest) != set(starts) or len({r[0] for r in rest.values()}) != len(starts) or any(r[1] != "1" or r[2] != "80" for r in rest.values()):
    bad.append("resting starts: one is missing, two are the same, one is in pieces or has not all its taps")
if len(other) != 20 or any(rest.get(k) != v for k, v in other.items()):
    bad.append("the other body at rest is not the same body")
away = [int(r[3]) for r in rest.values()]
print(f"AT REST, TAPS FROM ABOVE: starts {len(rest)}, different states {len({r[0] for r in rest.values()})}; with any away {sum(a > 0 for a in away)}, with more than 2 away {sum(a > 2 for a in away)}, most {max(away, default=0)}, away at the end in {sum(r[4] != '0' for r in rest.values())}; the other body the same in {sum(rest.get(k) == v for k, v in other.items())} of {len(other)} starts")
print("\n".join(f"  start {k}: {r}" for k, r in sorted(rest.items()) if r[3] != "0"))
line_of = re.compile(r"MOVED (\w+), (\S+) m, (\w), start (\d+): tap (\d+) steps after letting go, (\d+) particles, .* after 1 to 12 steps \[(.*)\] m$")
moved = {}
for part in sorted(here.glob("moved-*.txt")):
    text = part.read_text(encoding="utf-8").splitlines()
    if "pairs missed 0" not in text:
        bad.append(f"{part.name}: pairs missed")
    for line in text:
        if m := line_of.match(line):
            print(line)
            moved.setdefault(m.groups()[:3], {})[int(m[4])] = [float(n) for n in m[7].split(", ")]
if len(moved) != 8 or any(set(v) != set(range(1, 21)) or any(len(n) != 12 for n in v.values()) for v in moved.values()):
    bad.append("moved: a run is missing")
for key, of in sorted(moved.items()):
    print(f"MOVED, 20 STARTS, {', '.join(key)}: smallest / middle / largest in mm after 1 to 12 steps: " + ", ".join(f"{1000 * min(n):.1f} / {500 * (sorted(n)[9] + sorted(n)[10]):.1f} / {1000 * max(n):.1f}" for n in zip(*of.values())))
print("\n".join("BAD " + b for b in bad))
sys.exit(1 if bad else 0)
