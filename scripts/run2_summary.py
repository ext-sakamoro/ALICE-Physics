#!/usr/bin/env python3
# Temporary: reads the rows of one job of the second list and says what held.
# usage: run2_summary.py <five|touch|held> <log> <places> <directory with the single hops>
import math
import pathlib
import re
import sys

job, log, places, single = sys.argv[1], *map(pathlib.Path, sys.argv[2:5])
text = log.read_text(encoding="utf-8").splitlines()
runs = [line for line in text if line.startswith("RUN ")]
red = []


def value(line, key):
    found = re.search(rf"(?:^| ){re.escape(key)} (Some\(\d+\)|None|-?[\d.]+(?:e-?\d+)?)", line)
    assert found, (key, line)
    word = found[1]
    if word == "None":
        return None
    return float(word[5:-1] if word.startswith("Some") else word)


def middle(values):
    values = sorted(values)
    half = len(values) // 2
    return values[half] if len(values) % 2 else (values[half - 1] + values[half]) / 2


arms = {}
for line in runs:
    arms.setdefault(line.split()[1], []).append(line)
wanted = {
    "five": {"five-W": 100, "five-F": 100},
    "touch": {f"edge-{w}{d}": 100 for w in "TLS" for d in "em"},
    "held": dict.fromkeys(
        ["land-A", "land-B", "held-aA", "held-bA", "held-c0", "held-dA", "held-eA", "held-fA"]
        + ["held-dB", "held-eB", "held-fB"],
        30,
    ),
}[job]
if {a: len(v) for a, v in arms.items()} != wanted:
    red.append(f"runs {({a: len(v) for a, v in arms.items()})}, not {wanted}")

for arm, lines in arms.items():
    torn = [line.split()[2] for line in lines if value(line, "most") > 1]
    reach = max(value(line, "reach_cm") for line in lines)
    word = "RED" if torn else "held" if reach <= 10.1 else "held, with less than 0.5 cm to spare"
    print(
        f"PIECES {arm} runs {len(lines)} torn {len(torn)} {torn} reach_cm {reach:.2f}"
        f" steps {sum(int(value(line, 'compared')) for line in lines)}"
        f" cut {sum(int(value(line, 'cut')) for line in lines)}: {word}"
    )
free = sum(int(value(line, "free")) for line in runs)
print(
    f"FREE steps {free} largest_difference {max(value(line, 'differ') for line in runs):.2e} m/s;"
    f" off the floor with a push from below {sum(int(value(line, 'pushed')) for line in runs)} steps,"
    f" at most {max(value(line, 'push_weights') for line in runs):.3f} weights"
)
breaks = [line.split()[1:3] for line in runs if value(line, "differ") > 1e-12]
if breaks:
    red.append(f"off the floor the speed is not from the pull and gravity alone in {len(breaks)} runs, first {breaks[0]}")
if free == 0:
    red.append("no step without the floor was compared")

# the first hop against the single hop of the same start
compared = steps = differ = 0
for arm in arms:
    if not (arm.startswith(("five", "land")) or arm in ("edge-Te", "edge-Tm", "edge-Le", "edge-Lm")):
        continue
    for line in arms[arm]:
        seed = line.split()[2]
        if arm.startswith("five"):
            first = next(x for x in text if x.startswith(f"FIVE {arm[-1]} {seed} hop 1 "))
            until = int(value(first, "steps"))
        else:
            until = int(value(line, "at"))
        size = 250 * 12
        kept = [int(s) for s in (places / f"{arm}-{seed}.steps").read_text(encoding="utf-8").split()]
        mine = (places / f"{arm}-{seed}.f32").read_bytes()
        other = (single / "places" / f"hop-R-{seed}.f32").read_bytes()
        until = min(until, 120)
        assert kept[:until] == list(range(until)), (arm, seed, until, kept[:until][-3:])
        compared += 1
        steps += until
        differ += mine[: until * size] != other[: until * size] or len(mine) < until * size
print(f"FIRST HOP runs {compared} steps {steps} that differ from the single hop {differ}")
if differ:
    red.append(f"{differ} first hops differ")
if compared == 0:
    red.append("no first hop was compared")

if job == "five":
    alone = {}
    for line in (single / "hops.txt").read_text(encoding="utf-8").splitlines():
        if line.startswith("HOP main ") and line.split()[3] == "R":
            alone[line.split()[2]] = (value(line, "lift_m"), value(line, "allowed"))
    hops = [line for line in text if line.startswith("FIVE ")]
    if len(hops) != 1000:
        red.append(f"{len(hops)} hops, not 1000")
    same = 0
    for line in hops:
        word = line.split()
        if word[1] == "W" and word[4] == "1":
            got = (value(line, "lift_m"), value(line, "rest"))
            same += got == alone[word[2]]
    print(f"FIRST HOP lift and waiting time as in the single hop: {same} of 100")
    if same != 100:
        red.append("the first hop is another one")
    for arm in "WF":
        for n in "12345":
            of = [x for x in hops if x.split()[1] == arm and x.split()[4] == n]
            lift = [value(x, "lift_m") for x in of]
            way = [value(x, "way_m") for x in of]
            rest = [value(x, "rest") for x in of]
            came = [r for r in rest if r is not None]
            print(
                f"HOP {arm} {n} lift_m {min(lift):.4f} {middle(lift):.4f} {max(lift):.4f}"
                f" under_0.2 {sum(x < 0.2 for x in lift)} under_0.16 {sum(x < 0.16 for x in lift)}"
                f" way_m middle {middle(way):.4f} largest {max(way):.4f}"
                f" wait_steps {f'{min(came):.0f} {middle(came):.0f} {max(came):.0f}' if came else 'none'}"
                f" not_in_5_s {len(rest) - len(came)}"
                f" longest_short_spell {max(int(value(x, 'short_spell')) for x in of)}"
            )
        way = [value(x, "way_m") for x in arms[f"five-{arm}"]]
        print(f"AFTER FIVE {arm} way_m middle {middle(way):.4f} largest {max(way):.4f}")

if job == "touch":
    for arm, lines in arms.items():
        hit = [value(x, "hit") for x in lines]
        rest = [value(x, "rest") for x in lines]
        shares = [max(float(re.search(r"shares \[([\d.e-]+), ([\d.e-]+)\]", x)[k]) for x in lines) for k in (1, 2)]
        print(f"POKE {arm} hit {min(hit):.0f} to {max(hit):.0f} not_at_rest_in_5_s {rest.count(None)} s_most A {shares[0]:.4f} B {shares[1]:.4f}")
        if arm.startswith("edge-S"):
            for name, share in zip("AB", shares):
                if share > 0:
                    print(f"BAND {name} RED: damping {share:.4f} in {arm}")

if job == "held":
    own = {"a": 7.0, "b": 7.0, "d": 1.0, "e": 8.5}
    site = {"a": ("last_0.5_s_cm", 2.0), "b": ("last_0.5_s_cm", 2.0), "d": ("swing_cm", 1.0), "e": ("last_1.0_s_cm", 2.0)}
    for arm, lines in arms.items():
        most = lambda key: max(value(x, key) for x in lines)
        print(
            f"HOLD {arm} swing_cm {most('swing_cm'):.2f} last_1.0 {most('last_1.0_s_cm'):.2f}"
            f" last_0.5 {most('last_0.5_s_cm'):.2f} change_up {most('change_up'):.3f}"
            f" change_level {most('change_level'):.3f} back_up {most('back_up'):.0f} back_level {most('back_level'):.0f}"
            f" whole_up {most('whole_up'):.3f} whole_level {most('whole_level'):.3f} s_whole {most('s_whole'):.3f}"
            f" s_turns {most('s_turns'):.0f} on_floor_most {most('on_floor'):.0f} highest_cm {most('highest_cm'):.1f}"
            f" not_at_rest_in_5_s {sum(value(x, 'rest') is None for x in lines)}"
        )
        kind = arm[5]
        if arm.startswith("land"):
            continue
        if kind == "f":
            print(f"LIMIT {arm} s 0: {'held' if most('s_whole') == 0 else 'RED for the band'}")
        if kind not in own:
            continue
        halves = 0
        if kind == "e":
            for x in lines:
                turns = [float(y) for y in re.findall(r"\(\d+, ([-\d.]+)\)", re.search(r"turns \[(.*?)\] change_up", x)[1])]
                size = [abs(b - a) * 100 for a, b in zip(turns, turns[1:])]
                halves += any(a > 1 and b > a / 2 for a, b in zip(size, size[2:]))
        whole = f" whole_up {most('whole_up') <= 1.0}" if kind == "d" else ""
        print(
            f"LIMIT {arm} trial: swing {most('swing_cm') <= own[kind]}"
            f" change {max(most('change_up'), most('change_level')) <= 1.0}{whole}"
            f" reversals {max(most('back_up'), most('back_level')) <= 4} not_halved_in_a_turn {halves}"
            f" | site: {site[kind][0]} {most(site[kind][0]):.2f} of {site[kind][1]} {most(site[kind][0]) <= site[kind][1]}"
        )
    pairs = {x.split()[2]: x for x in arms.get("held-aA", [])}
    larger = sum(value(x, "swing_cm") > value(pairs[x.split()[2]], "swing_cm") for x in arms.get("held-c0", []))
    print(f"DAMPING without it the swing is larger in {larger} of 30")
    if larger != 30:
        red.append("the damping is not seen")

for line in text:
    if line.startswith("RED"):
        red.append(line)
print("SUMMARY", "NOT TO BE READ: " + "; ".join(red) if red else "checks held")
assert math.isfinite(free)
sys.exit(bool(red))
