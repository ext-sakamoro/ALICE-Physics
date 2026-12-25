#!/usr/bin/env python3
# Temporary: reads the rows of one job of the second list and says what held.
# usage: run2_summary.py <five|touch|held> <log> <places> <directory with the single hops>
import math
import pathlib
import re
import struct
import sys

job, log, places, single = sys.argv[1], *map(pathlib.Path, sys.argv[2:5])
# "held" is the goal 0.60 m beside 0.70; "held-55" and "held-50" have the lower goal alone
job, _, lower = job.partition("-")
# "whole-60", "whole-55", "whole-50": the held list of one goal, the first band alone, with the level
# damping whole at every height
# "both-60", "both-55", "both-50": the same with the damping whole up and down too, named "W"
letter = "W" if job == "both" else "A"
whole = job in ("whole", "both")
job = "held" if whole else job
goal = lower or "60"
# "held-60": only the hand that lets go at the top, and arm a to compare it with
top = lower == "60" and not whole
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


def landing(floor, end):
    """The first step of the fall. `end` is the first step without the hand. A body off the floor at
    the last step of the pull falls from the first step on the floor on; one on the floor from `end`."""
    if floor[end - 1]:
        return end
    return next((t for t in range(end, len(floor)) if floor[t]), None)


def flattest(up, land):
    """The first step after the landing at which the middle no longer sinks, after it has sunk."""
    sank = False
    for t in range(land, len(up)):
        if up[t] < 0:
            sank = True
        elif sank:
            return t
    return None


def apart(rows, begin, land):
    """Tears as (step, pieces, outside): before the pull, in it (the flight after the hand is its
    own), in the fall. The unbroken row of torn steps over the landing step stays with the pull."""
    steps = {r[0] for r in rows}
    over = land
    if land - 1 in steps:
        while over in steps:
            over += 1
    return (
        [r for r in rows if r[0] < begin],
        [r for r in rows if begin <= r[0] < over],
        [r for r in rows if r[0] >= over],
        over > land,
    )


def fall_within(falls):
    """At most 1 torn start of 100, in it at most 2 particles apart for at most 3 steps in all, and
    whole again at the last step. A start is its tears of the fall and its own last step."""
    torn = [(f, last) for f, last in falls if f]
    return len(torn) * 100 <= len(falls) and all(
        len(f) <= 3 and max(r[2] for r in f) <= 2 and f[-1][0] < last for f, last in torn
    )


OFF, ON = [False] * 4, [True] * 3
# off the floor at the end of the pull (step 3), on it from step 6 on; and on it at the release
assert landing([False] * 6 + ON, 4) == 6 and landing([False] * 3 + [True] * 3, 4) == 4
assert landing([False, True, False, False, False, True], 3) == 5 and landing(OFF * 2, 4) is None
assert flattest([1.0, 0.3, 0.1, -0.5, -0.1, 0.0, 0.2], 1) == 5 and flattest([0.1, 0.2], 0) is None


def made(*steps):
    return [(t, 2, 1) for t in steps]


# in the flight: the pull's; on the landing step: the fall's; before the pull by itself
assert apart(made(1, 2, 5, 6, 8), 2, 6) == (made(1), made(2, 5, 6), made(8), True)
assert apart(made(4), 2, 6) == ([], made(4), [], False)
assert apart(made(6, 7), 2, 6) == ([], [], made(6, 7), False)
assert apart(made(5, 6, 7, 9, 10), 2, 6) == ([], made(5, 6, 7), made(9, 10), True)
WHOLE = [([], 50)] * 99
assert fall_within([*WHOLE, ([], 50)]) and fall_within([*WHOLE, (made(5, 8, 9), 50)])
assert not fall_within([*WHOLE, (made(5, 6, 8, 9), 50)])
assert fall_within([*WHOLE, ([(5, 3, 2)], 50)]) and not fall_within([*WHOLE, ([(5, 2, 3)], 50)])
assert not fall_within([*WHOLE[:98], (made(5), 50), (made(6), 50)]) and not fall_within([([], 50), (made(5), 50)])
# every start has its own last step: torn at 50 is whole again in 51 steps and is not in 50
assert not fall_within([*WHOLE, (made(49, 50), 50)]) and fall_within([*WHOLE, (made(49, 50), 51)])
assert not fall_within([*WHOLE, (made(50, 51), 51)])


class Case:
    """One start of the held list, its steps read from the kept lines."""

    def __init__(self, line):
        arm, self.seed = line.split()[1:3]
        raw = (places / f"{arm}-{self.seed}.f64").read_bytes()
        rows = list(struct.iter_unpack("<14d", raw))
        assert len(rows) == int(value(line, "compared")), line
        floor, reach = [r[11] == 1.0 for r in rows], [r[13] * 100 for r in rows]
        torn = [int(n) for n in re.findall(r"\d+", re.search(r"torn_steps \[(.*?)\] ", line)[1])]
        sizes = [(int(a), int(b)) for a, b in re.findall(r"\((\d+), (\d+)\)", re.search(r"torn_sizes \[(.*?)\] let_go", line)[1])]
        assert torn == [t for t, r in enumerate(rows) if r[12] == 1.0] and len(torn) == len(sizes), line
        begin = 0 if arm.startswith("held") else int(value(line, "at"))
        self.go, self.last = int(value(line, "let_go")), len(rows) - 1
        self.height = value(line, "go_cm")
        self.land = landing(floor, self.go)
        assert begin < self.go and self.land is not None, line
        self.flat = flattest([r[9] for r in rows], self.land)
        self.before, self.pull, self.fall, self.over = apart(
            [(t, *s) for t, s in zip(torn, sizes)], begin, self.land
        )
        self.reach = max(reach[begin : self.land]), max(reach[self.land :])


def release(up):
    """The first step without the hand: the one after the middle, having risen, no longer moves up."""
    rose = next(t for t, u in enumerate(up) if u > 0)
    return next(t for t in range(rose, len(up)) if up[t] <= 0) + 1


assert release([0.0, -0.1, 0.2, 0.5, 0.1, 0.0, -0.3]) == 6 and release([0.4, -0.1, 0.3]) == 2


def at_the_top(arm, lines):
    """The release against the kept lines, and every line up to it against arm a of the same band."""
    size, same, wrong = 14 * 8, 0, []
    for line in lines:
        seed, go = line.split()[2], int(value(line, "let_go"))
        mine, other = ((places / f"held-{w}{arm[-1]}-{seed}.f64").read_bytes() for w in "ga")
        rows = list(struct.iter_unpack("<14d", mine))
        height = [r[6] * 100 for r in rows]
        if release([r[9] for r in rows]) != go or max(range(go), key=height.__getitem__) != value(line, "top_step"):
            wrong.append(seed)
        same += len(other) > go * size and mine[: go * size] == other[: go * size]
        assert mine[: (go + 1) * size] != other[: (go + 1) * size], (arm, seed)
    print(f"TOP {arm} lines up to the release as in held-a{arm[-1]}: {same} of {len(lines)}; release not at the top {wrong}")
    if same != len(lines) or wrong:
        red.append(f"{arm}: the release")
    for key, word in (("let_go", "first step without the hand"), ("go_cm", "middle then"), ("top_cm", "highest middle"), ("width_cm", "width"), ("from_middle_cm", "farthest from the middle of the step"), ("from_release_cm", "farthest from the place of the release")):
        of = [value(x, key) for x in lines]
        print(f"TOP {arm} {word}: {min(of):.2f} mean {sum(of) / len(of):.2f} largest {max(of):.2f} in {lines[of.index(max(of))].split()[2]}")
    print(f"TOP {arm} not at rest in 5 s {sum(value(x, 'rest') is None for x in lines)}")


arms = {}
for line in runs:
    arms.setdefault(line.split()[1], []).append(line)
wanted = {
    "five": {"five-W": 100, "five-F": 100},
    "touch": {f"edge-{w}{d}": 100 for w in "TLFS" for d in "em"},
    "held": dict.fromkeys(
        [f"land-{letter}-{goal}", f"flat-{letter}-{goal}", "held-c0", *(f"held-{w}{letter}" for w in "abdefg")], 100
    ) if whole else dict.fromkeys(["held-aA", "held-aB", "held-gA", "held-gB"], 100) if top else dict.fromkeys(
        [f"{w}-{b}{g}" for w in ("land", "flat") for b in "AB" for g in ([f"-{goal}"] if lower else ["", "-60"])]
        + ["held-aA", "held-bA", "held-c0", "held-dA", "held-eA", "held-fA"]
        + ["held-dB", "held-eB", "held-fB"]
        + (["held-aB", "held-gA", "held-gB"] if lower else []),
        100,
    ),
}[job]
if {a: len(v) for a, v in arms.items()} != wanted:
    red.append(f"runs {({a: len(v) for a, v in arms.items()})}, not {wanted}")

if whole:
    # the setting as printed, and seen in the lines of the drag along the floor: with the goal still for
    # the first 90 steps, pull + 45 x + 6.7 v does not change from step to step while no cap acts
    for arm, lines in arms.items():
        if any((" level_damping true " in x) != (arm != "held-c0") for x in lines):
            red.append(f"{arm}: the setting of the level damping")
    moved, seen = 0.0, 0
    for line in arms.get(f"held-f{letter}", []):
        rows = list(struct.iter_unpack("<14d", (places / f"held-f{letter}-{line.split()[2]}.f64").read_bytes()))
        for axis in (0, 1, 2) if letter == "W" else (0, 2):
            sums = [
                b[2 + axis] + 45 * a[5 + axis] + 6.7 * a[8 + axis]
                for a, b in zip(rows[:89], rows[1:90])
                if abs(b[2 + axis]) < 15 and abs(a[8 + axis]) > 0.05
            ]
            seen += len(sums)
            moved = max([moved, *(abs(x - sums[0]) for x in sums)])
    print(f"LEVEL DAMPING whole in {seen} rows of held-f{letter} with 0.05 m/s and more, the sum moves by at most {moved:.2e} m/s2")
    if seen == 0 or moved > 1e-9:
        red.append("the level damping is not whole on the floor")

# the speeds down before every touch: middle, lowest particle, mean of the 12 lowest
for line in runs:
    found = re.search(r" touches \[(.*?)\] from ", line)
    if whole and found:
        arm, seed = line.split()[1:3]
        rows = list(struct.iter_unpack("<14d", (places / f"{arm}-{seed}.f64").read_bytes()))
        told = []
        for t, *speeds in re.findall(r"\((\d+), \[([-\d.e]+), ([-\d.e]+), ([-\d.e]+)\]\)", found[1]):
            t, speeds = int(t), [float(s) for s in speeds]
            if t and speeds[0] != -rows[t - 1][9]:
                red.append(f"{arm} {seed}: another speed at the touch {t} than in the rows")
            told.append(f"{t}:{'/'.join(f'{s:.2f}' for s in speeds)}/{sum(r[12] == 1.0 for r in rows[t : t + 20])}")
        print(f"TOUCHES {arm} {seed} (step:middle/lowest/12 lowest/torn steps of the 20 from it on) {' '.join(told)}")

for arm, lines in arms.items():
    torn = [line.split()[2] for line in lines if value(line, "most") > 1]
    reach = max(value(line, "reach_cm") for line in lines)
    word = "see its lines of the pull and of the fall" if job == "held" else "RED" if torn else "held" if reach <= 10.1 else "held, with less than 0.5 cm to spare"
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
if compared == 0 and not top:
    red.append("no first hop was compared")

# the flattest moment: found everywhere, and never the landing step, also where the middle still rises
flats = [x for x in text if x.startswith(("FIVE ", "RUN flat", "RUN edge-F"))]
between = [value(x, "between") for x in flats]
rising = sorted({x.split()[2] for x in flats if value(x, "up_then") >= 0 and (x[0] == "R" or " hop 1 " in x)})
if top:
    assert not flats
elif not between or None in between or min(between) < 1:
    red.append(f"the flattest moment: {between.count(None)} of {len(between)} not found, least steps {between[:1]}")
else:
    print(f"FLATTEST rows {len(between)} steps after the landing {min(between):.0f} to {max(between):.0f}; middle still rising at the landing in starts {rising}")
rows = [(value(x, "false_row"), " ".join(x.split()[1:5])) for x in flats]
if rows:
    print(f"FALSE START longest row of slow steps on the floor before the flattest moment {max(rows)[0]:.0f} in {max(rows)[1]}, of {len(rows)} hops; the next hop comes after 15")
if not rising and not top:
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
    held = {arm: [Case(line) for line in lines] for arm, lines in arms.items()}
    own = {"a": 7.0, "b": 7.0, "d": 1.0, "e": 8.5}
    site = {"a": ("last_0.5_s_cm", 2.0), "b": ("last_0.5_s_cm", 2.0), "d": ("swing_cm", 1.0), "e": ("last_1.0_s_cm", 2.0)}
    for arm, lines in arms.items():
        most = lambda key: max(value(x, key) for x in lines)
        kind = arm[5]
        if kind == "g":
            at_the_top(arm, lines)
        else:
            print(
                f"HOLD {arm} swing_cm {most('swing_cm'):.2f} last_1.0 {most('last_1.0_s_cm'):.2f}"
                f" last_0.5 {most('last_0.5_s_cm'):.2f} change_up {most('change_up'):.3f}"
                f" change_level {most('change_level'):.3f} back_up {most('back_up'):.0f} back_level {most('back_level'):.0f}"
                f" whole_up {most('whole_up'):.3f} whole_level {most('whole_level'):.3f} s_whole {most('s_whole'):.3f}"
                f" s_turns {most('s_turns'):.0f} on_floor_most {most('on_floor'):.0f} highest_cm {most('highest_cm'):.1f}"
                f" not_at_rest_in_5_s {sum(value(x, 'rest') is None for x in lines)}"
            )
        cases = held[arm]
        before = [c.seed for c in cases if c.before]
        if before:
            red.append(f"{arm}: in pieces before the pull in {before}")
        for k, (name, tears) in enumerate((("PULL", [c.pull for c in cases]), ("FALL", [c.fall for c in cases]))):
            rows = [r for tear in tears for r in tear]
            reach = [c.reach[k] for c in cases]
            print(
                f"{name} {arm} let go from {min(c.height for c in cases):.1f} to {max(c.height for c in cases):.1f} cm:"
                f" torn {sum(map(bool, tears))} of {len(cases)} steps {len(rows)}"
                f" most_pieces {max((r[1] for r in rows), default=1)} most_apart {max((r[2] for r in rows), default=0)}"
                f" reach_cm {max(reach):.2f} starts_from_10.1_cm_on {sum(x >= 10.1 for x in reach)}"
            )
            for c, tear in zip(cases, tears):
                if tear:
                    print(
                        f"TEAR {name} {arm} {c.seed} (step, pieces, apart) {tear} let_go {c.go} landing {c.land}"
                        f" flattest {c.flat} last {c.last}" + (" over the landing step" if c.over and name == "PULL" else "")
                    )
        if arm.endswith(f"-{goal}") or kind in "abdg" and arm.startswith("held"):
            word = "within the limit" if fall_within([(c.fall, c.last) for c in cases]) else "OVER THE LIMIT"
            print(f"FALL LIMIT {arm} goal 0.{goal} m: {word} (1 start of 100, 2 particles, 3 steps in all)")
        if arm.startswith(("land", "flat")):
            plain = {c.seed: c for c in held[f"held-a{letter}"]}
            pairs = [(c.seed, c.reach[1], plain[c.seed].reach[1]) for c in cases if c.seed in plain]
            print(
                f"FALL BESIDE held-a{letter} {arm} reaches further in {sum(a > b for _, a, b in pairs)} of {len(pairs)}, cm "
                + " ".join(f"{s}:{a:.2f}/{b:.2f}" for s, a, b in pairs)
            )
        if arm.startswith(("land", "flat")):
            print(f"PULL BEGINS {arm} first_up {min(value(x, 'first_up') for x in lines):.2f} to {max(value(x, 'first_up') for x in lines):.2f} middle_cm {min(value(x, 'middle_cm') for x in lines):.2f} to {max(value(x, 'middle_cm') for x in lines):.2f}")
            if lower:
                tears = "torn" if any(c.pull for c in cases) else "no tear"
                print(f"PULL LIMIT {arm} goal 0.{goal} m: {tears}")
            elif not arm.endswith("-60"):
                torn = [sum(bool(c.pull) for c in held.get(a, [])) for a in (arm, f"{arm}-60")]
                print(
                    f"GOAL {arm} pull torn at 0.70 m in {torn[0]}, at 0.60 m in {torn[1]}: "
                    + (
                        "no full pull at this moment with this band"
                        if torn[1]
                        else "the goal is 0.60 m or lower"
                        if torn[0]
                        else "the pull tears at neither"
                    )
                )
            continue
        if kind == "f" and letter == "A":
            print(f"LIMIT {arm} s 0: {'kept' if most('s_whole') == 0 else 'RED for the band'}")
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
    pairs = {x.split()[2]: x for x in arms.get(f"held-a{letter}", [])}
    larger = sum(value(x, "swing_cm") > value(pairs[x.split()[2]], "swing_cm") for x in arms.get("held-c0", []))
    print(f"DAMPING without it the swing is larger in {larger} of {len(pairs)}")
    if larger != 100 and not top:
        red.append("the damping is not seen")

for line in text:
    if line.startswith("RED"):
        red.append(line)
print("SUMMARY", "NOT TO BE READ: " + "; ".join(red) if red else "checks held")
assert math.isfinite(free)
sys.exit(bool(red))
