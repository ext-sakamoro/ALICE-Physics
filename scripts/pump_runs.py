"""The runs of the hand in time with the body, one line of JSON each as the releases have it: python3 pump_runs.py <rows.txt>
<directory of places> <pieces program> <pull> <goal m>. Every step of every run is read. Red if one is missing."""
import array
import json
import pathlib
import re
import subprocess
import sys

rows_file, places, program, pull, goal = sys.argv[1:]
WORDS = {"pump-A": "with the stop", "free-A": "without the stop"}
N, COLUMNS = 250, 14


def away(x):
    """The particles outside the largest group by the 10.6 cm rule, and each one's distance to that group."""
    left, all_groups = set(range(N)), []
    while left:
        group = [left.pop()]
        for a in group:
            near = [b for b in left if sum((x[3 * a + c] - x[3 * b + c]) ** 2 for c in range(3)) < 10.6**2]
            left.difference_update(near)
            group += near
        all_groups.append(group)
    all_groups.sort(key=len, reverse=True)
    body, out = all_groups[0], sorted(i for g in all_groups[1:] for i in g)
    return {i: min(sum((x[3 * i + c] - x[3 * j + c]) ** 2 for c in range(3)) for j in body) ** 0.5 / 100 for i in out}


count = 0
for line in pathlib.Path(rows_file).read_text(encoding="utf-8").splitlines():
    m = re.match(r"RUN (pump-A|free-A) (\d+) goal_m (\S+) .* let_go Some\((\d+)\) ", line)
    if not m:
        continue
    arm, start, go = m[1], int(m[2]), int(m[4])
    assert float(m[3]) == float(goal), line
    name = pathlib.Path(places) / f"{arm}-{start:03}"
    r, raw = array.array("d", name.with_suffix(".f64").read_bytes()), array.array("f", name.with_suffix(".f32").read_bytes())
    n = len(r) // COLUMNS
    assert len(raw) == 3 * N * n and len(r) == COLUMNS * n and go < n, (line, n, len(raw))
    r = [r[COLUMNS * k : COLUMNS * (k + 1)] for k in range(n)]
    drawn = [[int(c) if c != "-" else None for c in s.split()] for s in subprocess.run([program, str(name.with_suffix(".f32"))], check=True, capture_output=True, text=True).stdout.splitlines()]
    assert [d[0] for d in drawn] == list(range(n))
    broken = [d[0] for d in drawn if d[2] != 1 and d[5] != 1]
    out = {d[0]: away(raw[3 * N * d[0] : 3 * N * (d[0] + 1)]) for d in drawn if d[1]}
    assert all(len(out[d[0]]) == d[1] for d in drawn if d[1]), "the two counts of particles away differ"
    gone = [len(out.get(k, ())) for k in range(n)]
    high = [sorted(raw[3 * N * k + 1 : 3 * N * (k + 1) : 3])[237] / 100 for k in range(n)]
    low = [min(raw[3 * N * k + 1 : 3 * N * (k + 1) : 3]) for k in range(n)]
    floor = [s[11] == 1.0 for s in r]
    assert floor == [y < 1.0 for y in low], "the floor by the rows and by the places"
    lands = [k for k in range(1, n) if floor[k] and not floor[k - 1]]
    ends = [*lands[1:], n]
    touches = [[t, round(-r[t - 1][9], 4), max(gone[t:e]), sum(t <= b < e for b in broken), round(min(high[t : t + 40]), 4), int(t < go)] for t, e in zip(lands, ends)]
    times = []
    for i in sorted({i for o in out.values() for i in o}):
        k = 0
        while k < n:
            if i in out.get(k, ()):
                first = k
                while k < n and i in out.get(k, ()):
                    k += 1
                times.append([i, first, k - first, round(max(out[j][i] for j in range(first, k)), 4), None, int(k < n)])
            k += 1
    # the speed after the step it left in is read from the places: the places move by it in that step
    for t in times:
        i, k = t[:2]
        t[4] = round(sum((raw[3 * (N * k + i) + c] - raw[3 * (N * (k - 1) + i) + c]) ** 2 for c in range(3)) ** 0.5 * 0.6, 4) if k else 0.0
    row = longest = 0
    for g in gone:
        row = row + 1 if g else 0
        longest = max(longest, row)
    after = [t for t in lands if t >= go]
    turn = next((k for k in range(after[0], n) if r[k][9] > 0), n) if after else n
    until = after[1] if len(after) > 1 else n
    print(json.dumps({"pump": True, "pull": int(pull), "scene": f"{WORDS[arm]}, goal {goal} m", "start": start, "body": "band", "steps": n, "go": go, "at": [round(r[go - 1][6], 4), round(r[go - 1][9], 4)], "touches": touches,
                      "before": [max(gone[: lands[0]], default=0), sum(b < lands[0] for b in broken)], "most": max(gone), "over": sum(g > 2 for g in gone), "end": gone[-1], "longest": longest, "drawn": n,
                      "coarse": sum(d[2] != 1 for d in drawn), "broken": broken, "outside": [], "rebound": round(max(s[6] for s in r[turn : max(until, turn + 1)]), 4) if turn < n else None, "rest": round(high[-1], 4), "times": times, "soft": 0}))
    count += 1
assert count, "no run"
print(f"{count} runs, every step read", file=sys.stderr)
