"""Adds up the runs without the soft landing: python3 bare.py <directory> <pull>.. ; reads every *.jsonl under it, one line a
run. Red if a start, a row or a run is missing or there twice, a run is not drawn, or the soft landing pushed.
Nothing here judges a pull: it prints the counts of every row and the rates of the groups."""
import collections
import json
import math
import pathlib
import random
import re
import sys

here, pulls = pathlib.Path(sys.argv[1]), [int(p) for p in sys.argv[2:]]
SEED, DRAWS = 20261226, 10_000
WAYS = ("as it is", "2.2 level", "2.2 level on both axes")
GROUPS = {
    "R1": [f"R1, {w}" for w in WAYS],
    "R2": [f"R2, {w}" for w in WAYS],
    "R3": [f"R3 from {f}, {w}" for f in ("rest", "the top") for w in WAYS],
    "pulls down and slanting": [f"{d}, let go at {a}" for d in ("down", "slanting") for a in ("0.43 m", "0.49 m", "the fastest")],
    "pulls up": ["up, let go at the fastest"],
    "pulls across": ["across, one pull", *(f"to and fro {m} m" for m in ("0.67", "0.90", "1.80", "3.08"))],
    "set down or up": ["set 0.41 m, down 2.20 m/s", "set 0.34 m, down 2.20 m/s", "set 0.43 m, up 0.93 m/s", "set 0.43 m, down 1.60 m/s"],
    "thrown level": [f"ladder {h} m, {d}, 2.2 m/s" for h in ("0.43", "0.49") for d in ("one axis", "both axes level")],
    "reported only: thrown at 2.2 down or up": [f"ladder {h} m, {d}, 2.2 m/s" for h in ("0.43", "0.49") for d in ("down", "up", "up and one axis", "up and both axes")],
}
LAST = "reported only: thrown at 2.2 down or up"
PULLED = {row for group, rows in GROUPS.items() if group.startswith("pulls") for row in rows}
ROWS = [r for rows in GROUPS.values() for r in rows]
assert len(ROWS) == len(set(ROWS)) == 40
SETTINGS = [("none", 0)] + [(t, c) for t in ("above", "any side") for c in range(8)]
PUMPS = [f"{arm}, goal {goal} m" for goal in ("0.55", "0.60") for arm in ("with the stop", "without the stop")]
LINES = {
    "not in one piece": lambda r: bool(r["broken"] or r["outside"]),
    "more than 2 away": lambda r: r["over"] > 0,
    "loose at the end": lambda r: r["end"] > 0,
    "any away": lambda r: r["most"] > 0,
}
red, runs, never, pumps = [], {}, set(), {}


def bad(why):
    red.append(why)
    print("RED", why)


for file in sorted(here.rglob("*.jsonl")):
    for text in file.read_text(encoding="utf-8").splitlines():
        r = json.loads(text)
        who = (int(r["pull"]), r["body"], r["start"])
        if "never" in r:
            if (*who, r["never"]) in never:
                bad(f"twice: {who} {r['never']} never reached")
            never.add((*who, r["never"]))
            continue
        if r.get("pump"):
            if (*who, r["scene"]) in pumps:
                bad(f"twice: {who} {r['scene']}")
            pumps[(*who, r["scene"])] = r
            continue
        m = re.fullmatch(r"(?:pull )?(.+?)(?:, form the middle, cut (?:acted|idle))?, taps (none|above|any side), clock (\d)", r["scene"])
        assert m, r["scene"]
        key = (*who, m[1], (m[2], int(m[3])))
        if key in runs:
            bad(f"twice: {key}")
        runs[key] = r
if not runs:
    bad("no run at all")
for pull in pulls:
    for body in ("band", "whole"):
        for start in range(1, 21):
            for row in ROWS:
                got = [s for s in SETTINGS if (pull, body, start, row, s) in runs]
                wanted = [] if (pull, body, start, row) in never else SETTINGS
                if got != wanted:
                    bad(f"{pull} {body} start {start:02} {row}: {len(got)} runs, not {len(wanted)}")
    for start in range(1, 21):
        for scene in PUMPS:
            if (pull, "band", start, scene) not in pumps:
                bad(f"{pull} pumping, start {start:02} {scene}: missing")
for key, r in [*runs.items(), *pumps.items()]:
    if key[0] not in pulls or not 1 <= key[2] <= 20 or key[3] not in ROWS + PUMPS:
        bad(f"not asked for: {key}")
    if r["soft"]:
        bad(f"the soft landing pushed in {r['soft']} steps: {key}")
    if r["drawn"] == 0:
        bad(f"nothing drawn: {key}")


def too_high(k, r):
    """A pull that lifts the middle over 0.49 m before the first landing: reported beside, it decides nothing."""
    return k[3] in PULLED and r["top"] > 0.49


def three(values, form=".3f"):
    v = sorted(values)
    return f"{v[0]:{form}} / {v[len(v) // 2]:{form}} / {v[-1]:{form}}" if v else "none"


def exact(k, n):
    """The two-sided 95 % range of a share from k of n."""
    if n == 0:
        return 0.0, 1.0

    def below(p, k):
        return sum(math.comb(n, i) * p**i * (1 - p) ** (n - i) for i in range(k + 1))

    def root(f):
        a, b = 0.0, 1.0
        for _ in range(60):
            m = (a + b) / 2
            a, b = (m, b) if f(m) else (a, m)
        return a

    return (0.0 if k == 0 else root(lambda p: 1 - below(p, k - 1) < 0.025)), (1.0 if k == n else root(lambda p: below(p, k) > 0.025))


draw = random.Random(SEED)
DRAWN = [collections.Counter(draw.choices(range(20), k=20)) for _ in range(DRAWS)]


def share_range(hits, of, other=None):
    """2.5 to 97.5 % of the rate over the starts drawn again; with `other` of the difference to it."""
    out = []
    for d in DRAWN:
        n = sum(of[i] * k for i, k in d.items())
        rate = sum(hits[i] * k for i, k in d.items()) / n if n else None
        if other:
            m = sum(other[1][i] * k for i, k in d.items())
            rate = rate - sum(other[0][i] * k for i, k in d.items()) / m if m and n else None
        if rate is not None:
            out.append(rate)
    out.sort()
    return (out[int(0.025 * len(out))], out[min(len(out) - 1, int(0.975 * len(out)))]) if out else (0.0, 0.0)


def lands_in(r):
    """The touches with the middle going down. In the others the lowest particle dips to the floor while the body rises:
    they are no landings and stand in no rate, but what comes apart after them counts for the run."""
    return [t for t in r["touches"] if t[1] > 0]


def rising(r):
    return [t for t in r["touches"] if t[1] <= 0]


def landings(r):
    """Every landing: speed down before it, most away, steps not in one piece, lowest height of the body (95 %)."""
    return [t[1:5] for t in lands_in(r)]


def dips(some):
    """The touches of a rising body, counted apart: how many, and what was seen until the next touch."""
    return f"touches while the middle goes up {len(some)}: {sum(t[3] > 0 for t in some)} followed by not in one piece, {sum(t[2] > 2 for t in some)} by more than 2 away, {sum(t[2] > 0 for t in some)} by any away"


def fastest(of):
    return max((t[1] for r in of for t in r["touches"]), default=0.0)


def summed(of):
    """The largest sum of steps away that one particle has in one run."""
    most = 0
    for r in of:
        by = collections.Counter()
        for t in r["times"]:
            by[t[0]] += t[2]
        most = max(most, *by.values(), 0)
    return most


def leaves(of):
    times = [t for r in of for t in r["times"]]
    return f"times a particle was away {len(times)}, steps {three([t[2] for t in times], '.0f')} (one particle in one run at most {summed(of)}), farthest from the body {three([t[3] * 100 for t in times], '.1f')} cm, speed when leaving {three([t[4] for t in times], '.2f')} m/s, not back at the end {sum(1 - t[5] for t in times)}; runs that end with one away {sum(r['end'] > 0 for r in of)}"


print(f"RUNS {len(runs)}, never reached {len(never)}, pumping {len(pumps)}, starts drawn again {DRAWS} times with seed {SEED}")
told = {}
for pull in pulls:
    for body in ("band", "whole"):
        print(f"\nPULL {pull} BODY {body}{' (decides)' if body == 'band' else ' (beside it)'}")
        for group, rows in GROUPS.items():
            for row in rows:
                of = {k: r for k, r in runs.items() if k[:2] == (pull, body) and k[3] == row}
                gone = sorted(k[2] for k in never if k[:2] == (pull, body) and k[3] == row)
                if not of:
                    print(f"  ROW {row}: NOT JUDGED, never reached")
                    continue
                v = list(of.values())
                lands = [t for r in v for t in landings(r)]
                if not lands:
                    bad(f"{pull} {body} {row}: no landing")
                print(f"  ROW {row}: runs {len(v)}{f', starts that never come there {gone}' if gone else ''}; " + "; ".join(f"{name} {sum(map(f, v))}" for name, f in LINES.items())
                      + f"; most away {max(r['most'] for r in v)}, longest row of steps {max(r['longest'] for r in v)}; steps drawn {sum(r['drawn'] for r in v)}, not drawn {sum(r['steps'] - r['drawn'] for r in v)}, only one piece at 0.5 cm {sum(r['coarse'] - len(r['broken']) - len(r['outside']) for r in v)}")
                print(f"    middle at letting go {three([r['at'][0] for r in v])} m, up {three([r['at'][1] for r in v])} m/s; its top over 0.49 m in {sum(r['top'] > 0.49 for r in v)} runs; speed at a touch {three([t[0] for t in lands])} m/s, largest down before the first rebound {three([r['fastest'] for r in v])}; limit of every speed acted in {sum(r['limit'][0] for r in v)} steps on {sum(r['limit'][1] for r in v)} particles; {dips([t for r in v for t in rising(r)])}")
                high = [r for k, r in of.items() if too_high(k, r)]
                if high:
                    print(f"    TOP OVER 0.49 m (reported only, decides nothing) {len(high)} of {len(v)} runs: " + "; ".join(f"{name} {sum(map(f, high))}" for name, f in LINES.items()))
                print(f"    {leaves(v)}")
                for k, r in of.items():
                    if r["broken"] or r["outside"] or r["over"] or r["end"]:
                        print(f"    FAILS start {k[2]:02} taps {k[4][0]} clock {k[4][1]}: not in one piece in steps {r['broken'][:12]}{'..' if len(r['broken']) > 12 else ''}, most away {r['most']}, more than 2 in {r['over']} steps, at the end {r['end']}")
                    if r["outside"]:
                        print(f"    OUTSIDE THE WINDOWS start {k[2]:02} taps {k[4][0]} clock {k[4][1]}: not in one piece in steps {r['outside'][:20]}: the windows miss breaks")
            for taps in ("none", "above", "any side"):
                every = [(k, r) for k, r in runs.items() if k[:2] == (pull, body) and k[3] in rows and k[4][0] == taps]
                cell = [(k[2] - 1, r) for k, r in every if not too_high(k, r)]
                high = [r for k, r in every if too_high(k, r)]
                beside = f"; beside it, top over 0.49 m, {len(high)} runs: " + ", ".join(f"{name} {sum(map(f, high))}" for name, f in LINES.items()) if high else ""
                missing = sorted(set(range(1, 21)) - {i + 1 for i, _ in cell})
                if missing:
                    print(f"  NOT JUDGED {group}, taps {taps}: starts {missing}, no run that decides{beside if not cell else ''}")
                if not cell:
                    continue
                if beside:
                    print(f"  RATES of {group}, taps {taps}, are of the {len(cell)} runs that decide{beside}")
                for name, f in LINES.items():
                    hits, n = [0] * 20, [0] * 20
                    for i, r in cell:
                        hits[i] += f(r)
                        n[i] += 1
                    told[pull, body, group, taps, name] = (hits, n)
                    starts, there = sum(h > 0 for h in hits), sum(m > 0 for m in n)
                    a, b = exact(starts, there)
                    again = share_range(hits, n) if starts else None
                    print(f"  RATE {group}, taps {taps}, {name}: {sum(hits)} of {sum(n)} runs = {sum(hits) / sum(n):.4f}{f', starts drawn again {again[0]:.4f} to {again[1]:.4f}' if again else ''}; starts {starts} of {there}, exact {a:.3f} to {b:.3f}")
        v = [r for k, r in runs.items() if k[:2] == (pull, body)]
        if v:
            print(f"  BODY height at rest {three([r['rest'] * 100 for r in v], '.1f')} cm, lowest height after a landing {three([t[3] * 100 for r in v for t in landings(r)], '.1f')} cm, the middle after the first landing up to {three([r['rebound'] * 100 for r in v if r['rebound']], '.1f')} cm")
            before = [k for k, r in runs.items() if k[:2] == (pull, body) and any(r["before"])]
            print(f"  BEFORE THE FIRST LANDING: particles away or not in one piece in {len(before)} runs {before[:6]}")
    v = {k: r for k, r in pumps.items() if k[0] == pull}
    print(f"\nPULL {pull} PUMPING, body band")
    for scene in PUMPS:
        of = {k: r for k, r in v.items() if k[3] == scene}
        if not of:
            continue
        for held in (1, 0):
            lands = [(k, t) for k, r in of.items() for t in lands_in(r) if t[5] == held]
            if not lands:
                bad(f"{pull} {scene}: no landing {'held' if held else 'after letting go'}")
                continue
            for name, f in (("not in one piece", lambda t: t[3] > 0), ("more than 2 away", lambda t: t[2] > 2), ("any away", lambda t: t[2] > 0)):
                hits, n = [0] * 20, [0] * 20
                for k, t in lands:
                    hits[k[2] - 1] += f(t)
                    n[k[2] - 1] += 1
                again, (a, b) = share_range(hits, n), exact(sum(h > 0 for h in hits), 20)
                told[pull, "band", scene, "held" if held else "let go", name] = (hits, n)
                print(f"  RATE {scene}, {'held' if held else 'after letting go'}, {name}: {sum(hits)} of {sum(n)} landings = {sum(hits) / sum(n):.4f}, starts drawn again {again[0]:.4f} to {again[1]:.4f}; starts {sum(h > 0 for h in hits)} of 20, exact {a:.3f} to {b:.3f}")
            print(f"  APART {scene}, {'held' if held else 'after letting go'}: {dips([t for r in of.values() for t in rising(r) if t[5] == held])}")
            k, t = max(lands, key=lambda e: e[1][1])
            print(f"  FASTEST TOUCH {scene}, {'held' if held else 'after letting go'}: {t[1]:.4f} m/s, start {k[2]:02} step {t[0]}; all {three([t[1] for _, t in lands])}")
        w = list(of.values())
        print(f"  RUNS {scene}, every step whatever touch it follows: " + "; ".join(f"{name} {sum(map(f, w))} of {len(w)}" for name, f in LINES.items()))
        print(f"    runs with loose at the end {sum(r['end'] > 0 for r in w)}, most away {max(r['most'] for r in w)}; middle at letting go {three([r['at'][0] for r in w])} m, up {three([r['at'][1] for r in w])} m/s; height at rest {three([r['rest'] * 100 for r in w], '.1f')} cm, lowest after a landing {three([t[4] * 100 for r in w for t in r['touches']], '.1f')} cm, first rebound {three([r['rebound'] * 100 for r in w if r['rebound']], '.1f')} cm")
        print(f"    {leaves(w)}")
        for k, r in of.items():
            m, u = r["at"]
            fall = math.sqrt(u * u + 2 * 7.6 * max(m - 0.24, 0.0))
            if fall > math.sqrt(2.2**2 + 2 * 7.6 * 0.17):
                print(f"    ABOVE THE DECIDING THROWS start {k[2]:02}: let go at {m:.4f} m going {u:.3f} m/s, {fall:.3f} m/s at 0.24 m")
    deciding = [(k, r) for k, r in runs.items() if k[:2] == (pull, "band") and k[3] not in GROUPS[LAST] and not too_high(k, r)]
    # a hand's touches come without taps, and a tap can make a touch faster than the throw was
    thrown = max((lands_in(r)[0][1] for k, r in deciding if k[4][0] == "none" and lands_in(r)), default=0.0)
    for arm in ("with the stop", "without the stop"):
        hand = fastest([r for k, r in v.items() if arm in k[3] and k[3].startswith(arm)])
        print(f"  COVERED? {arm}: fastest touch pumping {hand:.4f} m/s, fastest first touch of the deciding throws without taps {thrown:.4f} m/s (any touch, with taps too: {fastest([r for _, r in deciding]):.4f}): {'covered' if hand <= thrown else 'NOT covered, the pull is open'}")
    print(f"\nPULL {pull} BY THE SPEED AT THE TOUCH (m/s): landings, any away, more than 2 away, not in one piece")
    for word, some in (("without taps, band", [t[1:5] for k, r in runs.items() if k[:2] == (pull, "band") and k[4][0] == "none" for t in lands_in(r)]),
                       ("with taps, band", [t[1:5] for k, r in runs.items() if k[:2] == (pull, "band") and k[4][0] != "none" for t in lands_in(r)]),
                       ("without taps, whole", [t[1:5] for k, r in runs.items() if k[:2] == (pull, "whole") and k[4][0] == "none" for t in lands_in(r)]),
                       ("with taps, whole", [t[1:5] for k, r in runs.items() if k[:2] == (pull, "whole") and k[4][0] != "none" for t in lands_in(r)]),
                       ("pumping", [t[1:5] for r in v.values() for t in lands_in(r)])):
        table = collections.defaultdict(lambda: [0] * 4)
        for speed, away, torn, _ in some:
            c = table[min(max(math.floor(speed * 5 + 1e-9), 4), 17)]
            for i, yes in enumerate((True, away > 0, away > 2, torn > 0)):
                c[i] += yes
        for c in range(4, 18):
            at = "under 1.0" if c == 4 else "over 3.4" if c == 17 else f"{c / 5:.1f} to {(c + 1) / 5:.1f}"
            print(f"  SPEED {word}, {at}: " + (" ".join(map(str, table[c])) if c in table else "empty"))
compared = 0
for i, one in enumerate(pulls):
    for two in pulls[i + 1 :]:
        print(f"\nPULL {one} AGAINST {two}, start by start")
        for key in sorted({k[1:] for k in told if k[0] in (one, two)}):
            if (one, *key) not in told or (two, *key) not in told:
                print(f"  {', '.join(key)}: not judged at {one if (one, *key) not in told else two}")
                continue
            (h, n), (g, m) = told[(one, *key)], told[(two, *key)]
            if not any(h) and not any(g):
                continue
            compared += 1
            pairs = [(h[s] / n[s], g[s] / m[s]) for s in range(20) if n[s] and m[s]]
            a, b = share_range(h, n, (g, m))
            clear = (a > 0 or b < 0) and max(sum(x > 0 for x in h), sum(x > 0 for x in g)) >= 6
            print(f"  {', '.join(key)}: lower in {sum(x < y for x, y in pairs)}, equal {sum(x == y for x, y in pairs)}, higher {sum(x > y for x, y in pairs)}, not judged in {20 - len(pairs)}; difference {a:+.4f} to {b:+.4f}: {('fewer in ' + str(one if b < 0 else two)) if clear else 'not told apart by 20 starts'}")
print(f"\nCELLS COMPARED {compared}: one single 'fewer' among so many can be chance")
print(f"SUMMARY {'RED ' + str(len(red)) if red else 'complete'}")
sys.exit(bool(red))
