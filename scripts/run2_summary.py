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


def apart(torn, sizes, begin, end):
    """Tears before the pull, in it and in the fall after it, as (step, pieces, outside), and the
    mark: in pieces at the last step of the pull. The tears of such a start after the end do not
    count as tears of the fall."""
    assert len(torn) == len(sizes) and begin < end, (torn, sizes, begin, end)
    rows = [(t, *s) for t, s in zip(torn, sizes)]
    mark = any(t == end - 1 for t in torn)
    return (
        [r for r in rows if r[0] < begin],
        [r for r in rows if begin <= r[0] < end],
        [] if mark else [r for r in rows if r[0] >= end],
        mark,
    )


assert apart([9, 10, 159, 160, 185], [(2, 1)] * 5, 10, 160) == ([(9, 2, 1)], [(10, 2, 1), (159, 2, 1)], [], True)
assert apart([12, 160, 185], [(2, 1), (3, 4), (2, 1)], 10, 160) == ([], [(12, 2, 1)], [(160, 3, 4), (185, 2, 1)], False)


def tears(line):
    torn = [int(n) for n in re.findall(r"\d+", re.search(r"torn_steps \[(.*?)\] ", line)[1])]
    sizes = [(int(a), int(b)) for a, b in re.findall(r"\((\d+), (\d+)\)", re.search(r"torn_sizes \[(.*?)\] let_go", line)[1])]
    begin = 0 if line.startswith("RUN held") else int(value(line, "at"))
    return apart(torn, sizes, begin, int(value(line, "let_go")))


arms = {}
for line in runs:
    arms.setdefault(line.split()[1], []).append(line)
wanted = {
    "five": {"five-W": 100, "five-F": 100},
    "touch": {f"edge-{w}{d}": 100 for w in "TLFS" for d in "em"},
    "held": dict.fromkeys(
        [f"{w}-{b}{g}" for w in ("land", "flat") for b in "AB" for g in ("", "-60")]
        + ["held-aA", "held-bA", "held-c0", "held-dA", "held-eA", "held-fA"]
        + ["held-dB", "held-eB", "held-fB"],
        30,
    ),
}[job]
if {a: len(v) for a, v in arms.items()} != wanted:
    red.append(f"runs {({a: len(v) for a, v in arms.items()})}, not {wanted}")

for arm, lines in arms.items():
    torn = [line.split()[2] for line in lines if value(line, "most") > 1]
    reach = max(value(line, "reach_cm") for line in lines)
    word = "torn, see the lines of the pull and of the fall" if torn and job == "held" else "RED" if torn else "held" if reach <= 10.1 else "held, with less than 0.5 cm to spare"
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
    if not arm.startswith(("five", "land", "flat", "edge-T", "edge-L", "edge-F")):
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

# the flattest moment: found everywhere, and never the landing step, also where the middle still rises
flats = [x for x in text if x.startswith(("FIVE ", "RUN flat", "RUN edge-F"))]
between = [value(x, "between") for x in flats]
rising = sorted({x.split()[2] for x in flats if value(x, "up_then") >= 0 and (x[0] == "R" or " hop 1 " in x)})
if not between or None in between or min(between) < 1:
    red.append(f"the flattest moment: {between.count(None)} of {len(between)} not found, least steps {between[:1]}")
else:
    print(f"FLATTEST rows {len(between)} steps after the landing {min(between):.0f} to {max(between):.0f}; middle still rising at the landing in starts {rising}")
rows = [(value(x, "false_row"), " ".join(x.split()[1:5])) for x in flats]
if rows:
    print(f"FALSE START longest row of slow steps on the floor before the flattest moment {max(rows)[0]:.0f} in {max(rows)[1]}, of {len(rows)} hops; the next hop comes after 15")
if not rising:
    red.append("no start lands before its top: the definition is not tried")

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
                f" landing_to_flattest {min(value(x, 'between') or 0 for x in of):.0f} to {max(value(x, 'between') or 0 for x in of):.0f}"
                f" top_then_cm {min(value(x, 'top_then_cm') for x in of):.2f} to {max(value(x, 'top_then_cm') for x in of):.2f}"
                f" longest_short_spell {max(int(value(x, 'short_spell')) for x in of)}"
            )
        way = [value(x, "way_m") for x in arms[f"five-{arm}"]]
        print(f"AFTER FIVE {arm} way_m middle {middle(way):.4f} largest {max(way):.4f}")

if job == "touch":
    for line_of in "em":
        at = {w: {x.split()[2]: value(x, "at") for x in arms.get(f"edge-{w}{line_of}", [])} for w in "TL"}
        later = [at["L"][s] - at["T"][s] for s in at["T"]]
        print(f"TOP AND LANDING line {line_of}: the same step in {later.count(0)} of {len(later)} starts, landing {min(later):+.0f} to {max(later):+.0f} steps from the top")
    for arm, lines in arms.items():
        hit = [value(x, "hit") for x in lines]
        rest = [value(x, "rest") for x in lines]
        shares = [max(float(re.search(r"shares \[([\d.e-]+), ([\d.e-]+)\]", x)[k]) for x in lines) for k in (1, 2)]
        print(f"POKE {arm} hit {min(hit):.0f} to {max(hit):.0f} not_at_rest_in_5_s {rest.count(None)} s_most A {shares[0]:.4f} B {shares[1]:.4f}")
        if not arm.startswith("edge-S"):
            size = [[value(x, k) for x in lines] for k in ("at", "middle_cm", "top_cm")]
            print(f"BODY {arm} at step {min(size[0]):.0f} to {max(size[0]):.0f} middle_cm {min(size[1]):.2f} to {max(size[1]):.2f} highest_cm {min(size[2]):.2f} to {max(size[2]):.2f}")
        else:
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
        cases = {x.split()[2]: tears(x) for x in lines}
        before = [s for s, c in cases.items() if c[0]]
        pulled = {s: c[1] for s, c in cases.items() if c[1]}
        fell = {s: c[2] for s, c in cases.items() if c[2]}
        if before:
            red.append(f"{arm}: in pieces before the pull in {before}")
        print(
            f"PULL TEARS {arm} torn {len(pulled)} of {len(lines)} {pulled}"
            f" in pieces at its end {[s for s, c in cases.items() if c[3]]}"
        )
        if kind != "f":
            heights = [value(x, "go_cm") for x in lines]
            rows = [r for c in fell.values() for r in c]
            print(
                f"FALL TEARS {arm} let go from {min(heights):.1f} to {max(heights):.1f} cm: torn {len(fell)} of {len(lines)}"
                f" steps {len(rows)} most_pieces {max((r[1] for r in rows), default=1)}"
                f" most_apart {max((r[2] for r in rows), default=0)}"
                f" steps after the end {[(s, [r[0] - int(value(x, 'let_go')) for r in fell[s]]) for x in lines if (s := x.split()[2]) in fell]}"
            )
        if arm.startswith(("land", "flat")):
            print(f"PULL {arm} first_up {min(value(x, 'first_up') for x in lines):.2f} to {max(value(x, 'first_up') for x in lines):.2f} middle_cm {min(value(x, 'middle_cm') for x in lines):.2f} to {max(value(x, 'middle_cm') for x in lines):.2f}")
            if not arm.endswith("-60"):
                torn = [sum(bool(tears(x)[1]) for x in arms.get(a, [])) for a in (arm, f"{arm}-60")]
                print(
                    f"GOAL {arm} pull torn at 0.70 m in {torn[0]}, at 0.60 m in {torn[1]}: "
                    + (
                        "no full pull at this moment with this band"
                        if torn[1]
                        else "the goal is 0.60 m or lower"
                        if torn[0]
                        else "held at both"
                    )
                )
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
