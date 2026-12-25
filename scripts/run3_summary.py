#!/usr/bin/env python3
# Temporary: reads the rows of the five minutes and says what held.
# usage: run3_summary.py <log> <places> <starts>
import pathlib
import re
import struct
import sys

log, places, starts = pathlib.Path(sys.argv[1]), pathlib.Path(sys.argv[2]), int(sys.argv[3])
STEPS, MINUTE, READY = 18_000, 3600, 180
red, over = [], []


def middle(values):
    values = sorted(values)
    half = len(values) // 2
    return values[half] if len(values) % 2 else (values[half - 1] + values[half]) / 2


def split(torn, first, ready, following):
    """Tears of a move (from its first step to its ready step) and of the rest after it."""
    return (
        [r for r in torn if first <= r[0] < ready],
        [r for r in torn if ready <= r[0] < following],
    )


def hops_within(torn, hops):
    """At most 1 torn hop in 100, in it at most 2 particles for at most 3 steps in all."""
    return len(torn) * 100 <= hops and all(len(t) <= 3 and max(r[2] for r in t) <= 2 for t in torn)


def tears(*steps):
    return [(t, 2, 1) for t in steps]


assert split(tears(4, 5, 9, 10, 19, 20), 5, 10, 20) == (tears(5, 9), tears(10, 19))
assert hops_within([], 1) and hops_within([tears(1, 2, 3)], 100) and not hops_within([tears(1)], 99)
assert not hops_within([tears(1, 2, 4, 5)], 100) and not hops_within([tears(1), tears(2)], 199)
assert hops_within([[(1, 3, 2)]], 100) and not hops_within([[(1, 2, 3)]], 100)


class Move:
    def __init__(self, line):
        word = line.split()
        self.seed, self.n, self.kind = word[1], int(word[2]), word[3]
        step = lambda key: None if (w := re.search(rf" {key} (Some\((\d+)\)|None|\d+)", line))[1] == "None" else int(w[2] or w[1])
        self.first, self.since, self.end, self.ready = map(step, ("first", "since", "end", "ready"))
        self.wait = step("wait")
        number = lambda key: float(re.search(rf" {key} (-?[\d.]+)", line)[1])
        self.way, self.lift, self.lag, self.past = map(number, ("way_cm", "lift_cm", "lag_cm", "past_cm"))
        self.off, self.rest, self.out = map(number, ("off_cm", "rest_cm", "out_cm"))
        self.level = number("level_cm")
        self.given_up = re.search(r" given_up (None|Some\(.*?\)\)?) off_cm", line)[1]
        self.minute = self.first // MINUTE


text = log.read_text(encoding="utf-8").splitlines()
red += [line for line in text if line.startswith("RED")]
moves = {}
for line in text:
    if line.startswith("MOVE "):
        moves.setdefault(line.split()[1], []).append(Move(line))
runs = {line.split()[2]: line for line in text if line.startswith("ROAM ")}
if len(runs) != starts or set(runs) != set(moves):
    red.append(f"{len(runs)} runs and moves of {len(moves)}, not {starts}")
torn_hops, torn_crawls, torn_rests, before = [], [], [], []
for seed, line in sorted(runs.items()):
    band = line.split()[1]
    rows = list(struct.iter_unpack("<14d", (places / f"roam-{band}-{seed}.f64").read_bytes()))
    if len(rows) != STEPS or f" steps {STEPS} " not in line:
        red.append(f"{seed}: {len(rows)} steps")
    torn = [int(n) for n in re.findall(r"\d+", re.search(r"torn_steps \[(.*?)\] ", line)[1])]
    sizes = [(int(a), int(b)) for a, b in re.findall(r"\((\d+), (\d+)\)", re.search(r"torn_sizes \[(.*?)\] reach_cm", line)[1])]
    if torn != [t for t, r in enumerate(rows) if r[12] == 1.0] or len(sizes) != len(torn):
        red.append(f"{seed}: the torn steps are not those of the kept lines")
    torn = [(t, *s) for t, s in zip(torn, sizes)]
    mine = moves.get(seed, [])
    if [m.n for m in mine] != list(range(1, len(mine) + 1)) or int(re.search(r" moves (\d+)", line)[1]) != len(mine):
        red.append(f"{seed}: moves missing")
    before += [(seed, r) for r in torn if not mine or r[0] < mine[0].first]
    seen = 0
    for m, following in zip(mine, [*(x.first for x in mine[1:]), STEPS]):
        # the last move may be cut by the end of the five minutes
        in_move, in_rest = split(torn, m.first, STEPS if m.ready is None else m.ready, following)
        seen += len(in_move) + len(in_rest)
        for name, rest, to in (("move", in_move, torn_hops if m.kind == "hop" else torn_crawls), ("rest", in_rest, torn_rests)):
            if rest:
                to.append(rest)
                print(f"TEAR {seed} move {m.n} {m.kind} in the {name} (step, pieces, apart) {rest} first {m.first} end {m.end} ready {m.ready}")
        # the start rule, counted again from the lines: 15 slow steps in a row on the floor, none before
        if m.ready is not None:
            slow = lambda t: rows[t][11] == 1.0 and sum(c * c for c in rows[t][8:11]) ** 0.5 < 0.10
            if not all(slow(t) for t in range(m.ready - 15, m.ready)) or m.ready < m.end:
                red.append(f"{seed} move {m.n}: not ready at {m.ready}")
        if m.out > 151:
            print(f"OUTSIDE {seed} move {m.n} at {m.out} cm")
    if seen + sum(s == seed for s, _ in before) != len(torn):
        red.append(f"{seed}: tears outside every phase")
    print("ROAM", *line.split()[1:3], re.search(r"turned.*?\]", line)[0], re.search(r"reach_cm.*", line)[0])

every = [m for mine in moves.values() for m in mine]
hops, crawls = ([m for m in every if m.kind == k] for k in ("hop", "crawl"))
for minute in range(5):
    now = [m for m in every if m.minute == minute]
    ready = [m.ready - m.since for m in now if m.ready is not None]
    line = f"MINUTE {minute + 1} hops {sum(m.kind == 'hop' for m in now)} crawls {sum(m.kind == 'crawl' for m in now)} longest_until_ready_steps {max(ready, default=0)}"
    for name, values in (
        ("rest_after_hop_cm", [m.rest for m in now if m.kind == "hop" and m.ready is not None]),
        ("rest_after_crawl_cm", [m.rest for m in now if m.kind == "crawl" and m.ready is not None]),
        ("lift_cm", [m.lift for m in now if m.kind == "hop" and m.ready is not None]),
    ):
        if values:
            line += f" {name} {min(values):.2f} {middle(values):.2f} {max(values):.2f}"
    print(line)
for name, kind, key in (("rest height after hops", "hop", "rest"), ("rest height after crawls", "crawl", "rest"), ("lift", "hop", "lift")):
    changes, firsts = [], []
    for seed, mine in moves.items():
        part = [[getattr(m, key) for m in mine if m.kind == kind and m.minute == k and m.ready is not None] for k in (0, 4)]
        if all(part):
            first, last = (sum(p) / len(p) for p in part)
            changes.append((last - first) / first * 100)
            firsts.append(first)
    if len(changes) < 2:
        red.append(f"{name}: no start with both minutes")
        continue
    mean = sum(changes) / len(changes)
    scatter = (sum((c - mean) ** 2 for c in changes) / (len(changes) - 1)) ** 0.5
    if abs(mean) >= 5:
        over.append(f"drift of the {name}")
    print(
        f"DRIFT {name}: first minute {sum(firsts) / len(firsts):.3f} cm, last less first over {len(changes)} starts"
        f" mean {mean:+.2f} % middle {middle(changes):+.2f} % scatter {scatter:.2f} % from {min(changes):+.2f} to {max(changes):+.2f} %"
    )
late = [m for m in every if (m.ready if m.ready is not None else STEPS) - m.since > READY]
cut = [m for m in every if m.ready is None and m not in late]
print(f"READY within 3 s: later {[(m.seed, m.n, m.kind, m.ready and m.ready - m.since) for m in late]}, cut by the end of the run {len(cut)}")
if late:
    over.append("ready within 3 s")
lost = [(m.seed, m.n, m.given_up) for m in crawls if m.given_up != "None"]
came = [m for m in crawls if m.given_up == "None" and m.end is not None]
print(f"CRAWLS {len(crawls)} not arrived 3 s after the target {len(lost)} {lost}")
if came:
    after = [m.end - m.since for m in came]
    whole = [m for m in came if m.ready is not None]
    print(
        f"CRAWLS lag_cm {min(m.lag for m in came):.2f} to {max(m.lag for m in came):.2f}, furthest past the goal {max(m.past for m in came):+.2f} cm,"
        f" arrived {min(after)} to {max(after)} steps after the target, at rest {min(m.off for m in whole):.2f} to {max(m.off for m in whole):.2f} cm from the goal"
    )
print(
    f"TEARS hops {len(torn_hops)} of {len(hops)}, crawls {len(torn_crawls)} of {len(crawls)}, rests {len(torn_rests)}, before the first move {len(before)}"
)
for name, broken in (("hops", not hops_within(torn_hops, len(hops))), ("crawls and rests", torn_crawls or torn_rests or before)):
    if broken:
        over.append(f"tears of the {name}")
waits = sorted((m.wait, m.lift) for m in hops if m.ready is not None)
quarter = len(waits) // 4
if quarter:
    print(
        "LIFT by the wait before the jump, a quarter of the hops each: "
        + ", ".join(f"{q[0][0]}-{q[-1][0]} steps {sum(x[1] for x in q) / len(q):.2f} cm" for q in (waits[k * quarter : (k + 1) * quarter] for k in range(4)))
    )
if len(hops) < 300:
    print(f"HOPS {len(hops)}: under 300, nothing is said about hops")
if not crawls or not hops:
    red.append("no hop or no crawl")
print("LIMITS", "OVER: " + "; ".join(over) if over else "kept")
print("SUMMARY", "NOT TO BE READ: " + "; ".join(red) if red else "checks held")
sys.exit(bool(red))
