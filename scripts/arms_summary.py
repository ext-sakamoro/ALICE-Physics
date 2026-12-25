#!/usr/bin/env python3
# Temporary: reads the rows of the pulls along the floor and under it, of the goal that goes to the
# side and stands there, or of the hand in time with the body.
# usage: arms_summary.py <drag|drag-flat|still|pump> <log> <places>
import ast
import math
import pathlib
import re
import struct
import sys

job, log, places = sys.argv[1], *map(pathlib.Path, sys.argv[2:4])
assert job in ("drag", "drag-flat", "still", "pump")
job, _, flat_job = job.partition("-")
text = log.read_text(encoding="utf-8").splitlines()
runs = [line for line in text if line.startswith("RUN ")]
red = []

# the definitions of a landing, a tear and the limit are those of the other lists, not a copy
tree = ast.parse(pathlib.Path(__file__).with_name("run2_summary.py").read_text(encoding="utf-8"))
names = ("value", "landing", "apart", "fall_within")
found = [node for node in tree.body if isinstance(node, ast.FunctionDef) and node.name in names]
assert [node.name for node in found] == list(names)
exec(compile(ast.Module(found, []), "run2_summary.py", "exec"))

BANDS = {"A": (0.018, 0.068), "B": (0.010, 0.040)}
DT, G, FULL = 1 / 60, 7.6, 14 * 8


def smooth(z, low, high):
    u = min(1.0, max(0.0, (z - low) / (high - low)))
    return u * u * (3 - 2 * u)


def top_of(m, u):
    """The height the middle reaches by itself."""
    return m + max(u, 0.0) ** 2 / (2 * G)


def pull(goal, m, u, z, band, roof=None, flat=False):
    """The three parts of the pull, from the state at the start of the step. `flat`: the level
    damping is whole at every height."""
    s = smooth(z, *BANDS[band])
    s = (1.0, s, 1.0) if flat else (s, s, s)
    a = [min(15.0, max(-15.0, 45 * (g - x) - k * 6.7 * v)) for g, x, v, k in zip(goal, m, u, s)]
    if roof is not None and a[1] > 0:
        a[1] *= 1 - smooth(top_of(m[1], u[1]), roof - 0.01, roof)
    return a


assert pull((0, 0.6, 9), (0, 0.4, 0), (0, 1.0, 0), 0.0, "A") == [0, 45 * (0.6 - 0.4), 15.0]
assert abs(pull((0, 0.6, 0), (0, 0.4, 0), (0, 1.0, 0), 0.068, "A")[1] - (9 - 6.7)) < 1e-12
assert pull((0, 0, 0), (0, 0, 0), (1.0, 1.0, 1.0), 0.0, "A", flat=True) == [-6.7, 0, -6.7]
assert pull((0, 0.6, 0), (0, 0.48, 0), (0, 0, 0), 0.0, "B", 0.48)[1] == 0
assert abs(pull((0, 0.6, 0), (0, 0.475, 0), (0, 0, 0), 0.0, "B", 0.48)[1] - 45 * 0.125 / 2) < 1e-9
# the cap comes before the fade; a pull down is never faded
assert abs(pull((0, 5.0, 0), (0, 0.475, 0), (0, 0, 0), 0.0, "B", 0.48)[1] - 7.5) < 1e-9
assert pull((0, 0.0, 0), (0, 0.2, 0), (0, 3.0, 0), 0.0, "B", 0.48)[1] == -9


def triangle(k):
    """Away and back at 3 m/s, turning every 18 steps."""
    part = k % 36
    return 3 * DT * (part if part <= 18 else 36 - part)


def drag_goal(arm, k, low):
    """How far the goal is along its level way after `k` steps, and its height (m), for a middle that
    rested at the height `low`. Written from the wanted course, not from the program."""
    word, *more = arm.split("-")
    gone = 3 * k * DT
    if word == "still":
        return min(1.0, gone), int(more[1][1:]) / 1000
    if word == "drag":
        way = {"J": 1.5, "S": min(1.5, gone), "R": triangle(k)}[more[0]]
        return way, int(more[1][1:]) / 1000
    deep = max(-1.5, low - gone)
    if word == "under":
        # the level way begins with the step after the one that brings the goal to its depth
        return min(1.5, max(0.0, 3 * (k - down(low)) * DT)), deep
    if word == "lift" and k > 60:
        return 0.0, min(0.6, -1.5 + 3 * (k - 60) * DT)
    return 0.0, deep


def down(low):
    """The number of steps to 1.5 m under the floor."""
    return next(k for k in range(1000) if low - 3 * k * DT <= -1.5)


assert [round(triangle(k), 9) for k in (1, 18, 27, 36, 54, 90)] == [0.05, 0.9, 0.45, 0, 0.9, 0.9]
assert down(0.11) == 33 and drag_goal("under-t03-B", 33, 0.11) == (0, -1.5)
assert abs(drag_goal("under-t03-B", 34, 0.11)[0] - 0.05) < 1e-12
assert abs(drag_goal("lift-B", 61, 0.11)[1] + 1.45) < 1e-12 and drag_goal("lift-B", 200, 0.11)[1] == 0.6


class Start:
    def __init__(self, line):
        self.line, (self.arm, self.seed) = line, line.split()[1:3]
        self.raw = (places / f"{self.arm}-{self.seed}.f64").read_bytes()
        self.rows = rows = list(struct.iter_unpack("<14d", self.raw))
        assert len(rows) == int(value(line, "compared")), line
        torn = [int(n) for n in re.findall(r"\d+", re.search(r"torn_steps \[(.*?)\] ", line)[1])]
        sizes = [(int(a), int(b)) for a, b in re.findall(r"\((\d+), (\d+)\)", re.search(r"torn_sizes \[(.*?)\] let_go", line)[1])]
        assert torn == [t for t, r in enumerate(rows) if r[12] == 1.0] and len(torn) == len(sizes), line
        self.torn = [(t, *s) for t, s in zip(torn, sizes)]
        self.floor = [r[11] == 1.0 for r in rows]
        self.flat = " flat true " in line
        self.last, let_go = len(rows) - 1, value(line, "let_go")
        self.go = len(rows) if let_go is None else int(let_go)
        assert any(rows[self.go - 1][2:5]) and not any(any(r[2:5]) for r in rows[self.go :]), line
        if let_go is not None:
            self.land = landing(self.floor, self.go)
            assert self.land is not None, line
            _, self.pull, self.fall, self.over = apart(self.torn, 0, self.land)

    def goal(self, t):
        x, z = value(self.line, "goal_x"), value(self.line, "goal_z")
        if job != "pump":
            way, high = drag_goal(self.arm, t + 1, value(self.line, "goal_y"))
            return (x + way * value(self.line, "dir_x"), high, z + way * value(self.line, "dir_z"))
        up = value(self.line, "goal_m") if t == 0 or self.rows[t - 1][9] >= 0 else 0.0
        return (x, up, z)

    def differ(self):
        """The largest difference of a kept pull from the one worked out from the row before, and of
        the kept share from the height in it."""
        roof = value(self.line, "roof_m") if self.arm.startswith("pump") else None
        most = 0.0
        for t in range(1, self.go):
            r = self.rows[t - 1]
            wanted = pull(self.goal(t), r[5:8], r[8:11], r[0], self.arm[-1], roof, self.flat)
            share = smooth(r[0], *BANDS[self.arm[-1]])
            most = max(most, abs(share - self.rows[t][1]), *(abs(a - b) for a, b in zip(wanted, self.rows[t][2:5])))
        return most


arms = {}
for line in runs:
    if not line.startswith(("RUN held-", "RUN five-")):
        start = Start(line)
        arms.setdefault(start.arm, []).append(start)
CASES = [f"drag-{k}-h{h}-t{t}" for k in "JS" for h in ("000", "085", "170") for t in ("03", "06", "10")]
CASES += ["drag-R-h085-t15", "under-t03", "under-t06", "under-t10", "press", "lift"]
assert len(CASES) == 24
if job == "drag":
    # the other band stands beside in ten starts and wherever this one's share is not 0
    wanted = {f"{c}-B": 100 for c in CASES}
    wanted |= {a: len(s) for a, s in arms.items() if a[:-2] in CASES and a.endswith("-A") and len(s) >= 10}
elif job == "still":
    wanted = dict.fromkeys(("still-n-h300-A", "still-n-h300-B", "still-f-h300-B", "still-n-h000-B"), 8)
else:
    bands = {arm[-1] for arm in arms}
    assert len(bands) == 1, bands
    band = bands.pop()
    wanted = {f"pump-{band}": 100, f"free-{band}": 10}
if {a: len(s) for a, s in arms.items()} != wanted:
    red.append(f"runs {({a: len(s) for a, s in arms.items()})}, not {wanted}")
for arm, starts in arms.items():
    if any(s.flat != (bool(flat_job) or arm.startswith("still-f")) for s in starts):
        red.append(f"{arm}: the other damping")
# all runs of a start begin with the same places and speeds, those of the other lists too
begun = {}
for line in runs:
    begun.setdefault(line.split()[2], set()).add(re.search(r" from ([0-9a-f]{16})", line)[1])
if any(len(sums) != 1 for sums in begun.values()):
    red.append(f"starts that begin in several ways: {[s for s, sums in begun.items() if len(sums) != 1]}")


def spans(word, values, form=".2f"):
    values = list(values) or [float("nan")]
    return f"{word} {min(values):{form}} mean {sum(values) / len(values):{form}} largest {max(values):{form}}"


for arm, starts in arms.items():
    differ = max(s.differ() for s in starts)
    lines = [s.line for s in starts]
    print(f"PULL WORKED OUT {arm} {sum(s.go - 1 for s in starts)} steps, largest difference {differ:.2e} m/s2")
    if not differ < 1e-9:
        red.append(f"{arm}: another pull than the rule's")
    if job == "still":
        continue
    kept = True
    for name in ("pull", "fall"):
        tears = [getattr(s, name) for s in starts]
        rows = [r for tear in tears for r in tear]
        steps = [max((r[13] for r in (s.rows[: s.land] if name == "pull" else s.rows[s.land :])), default=0.0) * 100 for s in starts]
        good = fall_within([(tear, s.last) for tear, s in zip(tears, starts)])
        kept &= good
        print(
            f"{name.upper()} {arm} torn {sum(map(bool, tears))} of {len(starts)} steps {len(rows)}"
            f" most_apart {max((r[2] for r in rows), default=0)} reach_cm {max(steps):.2f}: {'within the limit' if good else 'OVER THE LIMIT'}"
        )
        for s, tear in zip(starts, tears):
            if tear:
                print(f"TEAR {name.upper()} {arm} {s.seed} (step, pieces, apart) {tear} let_go {s.go} landing {s.land} last {s.last}")
    change = max(abs(s.rows[t][3] - s.rows[t - 1][3]) for s in starts for t in range(1, s.go))
    print(
        f"ARM {arm} change_up_of_the_pull {change:.2f} m/s2, cut {sum(int(value(x, 'cut')) for x in lines)},"
        f" not_at_rest_in_5_s {sum(value(x, 'rest') is None for x in lines)}, push off the floor at most {max(value(x, 'push_weights') for x in lines):.3f} weights"
    )
    breaks = [s.seed for s in starts if value(s.line, "differ") > 1e-12]
    if breaks:
        red.append(f"{arm}: off the floor the speed is not from the pull and gravity alone in {breaks}")

def middle_of(values):
    values = sorted(values)
    return (values[(len(values) - 1) // 2] + values[len(values) // 2]) / 2


if job == "drag":
    shape = ("lowest_middle_cm", "near_cm", "lowest_cm")
    print("BESIDE resting bodies (thin, step), (least distance, step), (lowest, step):", *sorted({x.split(" shape ")[1] for x in text if x.startswith("REST ")})[:3], "..")
    for word in ("five-", "held-f"):
        lines = [x for x in runs if x.startswith(f"RUN {word}")]
        for key in ("reach_cm", "thin", *shape):
            print(f"BESIDE {word} {spans(key, (value(x, key) for x in lines), '.3f')}")
    pictures, verdicts = [], {}
    for n, case in enumerate(CASES):
        here = {s.seed: s for s in arms.get(f"{case}-B", [])}
        other = {s.seed: s for s in arms.get(f"{case}-A", [])}
        shares = {seed: max([0.0, *(smooth(r[0], *BANDS["B"]) for r in s.rows[: s.go])]) for seed, s in here.items()}
        missing = [seed for seed, share in shares.items() if share != 0 and seed not in other]
        unequal = [seed for seed, s in other.items() if shares.get(seed) == 0 and s.raw != here[seed].raw]
        said = [seed for seed, s in here.items() if abs(float(re.search(r"would \[(.*?), (.*?)\]", s.line)[2]) - shares[seed]) > 1e-12]
        if missing or unequal or said:
            red.append(f"{case}: the other band is missing in {missing}, differs without a share in {unequal}, share printed wrong in {said}")
        print(f"BANDS {case} share of B not 0 in {sum(map(bool, shares.values()))} of {len(here)}, of A {sum(max(r[0] for r in s.rows[: s.go]) > 0.018 for s in here.values())}, largest share of B {max(shares.values(), default=0):.4f}; same bytes in {sum(s.raw == here[seed].raw for seed, s in other.items())} of {len(other)} run with both")
        # a start without a share is the same run with either band
        for band, starts in {"B": here, "A": here | other}.items():
            starts = list(starts.values())
            lines = [s.line for s in starts]
            own = case.startswith(("under", "press", "lift"))
            word = "the page's stop at the floor" if own else "control" if case.startswith("drag-J") else "decides"
            good = [fall_within([(getattr(s, part), s.last) for s in starts]) for part in ("pull", "fall")]
            if own:
                slow = [s.seed for s in starts if value(s.line, "rest") is None or abs(value(s.line, "end_z_cm")) >= 0.1]
                good.append(not slow)
                print(f"CASE {case} band {band} not at rest at the resting height in 5 s: {slow}")
            verdicts[case, band] = word, all(good)
            print(f"CASE {case} band {band} ({word}): in the pull, after it{', at rest again' if own else ''}: {['kept' if g else 'MISSED' for g in good]}")
            caps = [[sum(abs(r[2 + k]) == 15.0 for r in s.rows[: s.go]) for s in starts] for k in range(3)]
            print(f"CASE {case} band {band} steps at the cap along x, up, z, in the middle of the starts {[middle_of(c) for c in caps]}, cut speeds in {sum(value(x, 'cut') > 0 for x in lines)} starts, {sum(int(value(x, 'cut')) for x in lines)} in all")
            if case.startswith("drag-S") and case.endswith("t06") and min(middle_of(caps[0]), middle_of(caps[2])) < 10:
                red.append(f"{case} {band}: fewer than 10 steps at the cap, the case does not test what it is for")
            for key in (
                "fastest_m_per_s", "before_cm", "after_cm", "highest_pull_cm", "highest_after_cm", "off_floor_pull", "off_floor_after",
                "width_cm", "from_middle_cm", "from_release_cm", "whole_run_from_middle_cm", "beyond_cm", "behind_cm", "beside_cm",
                "reach_cm", "thin", "tail_pull_cm", "tail_after_cm", "far_behind_pull", "far_behind_after", "end_z_cm", *shape,
            ):  # fmt: skip
                worst = max(starts, key=lambda s: value(s.line, key), default=None)
                print(f"CASE {case} band {band} {spans(key, (value(x, key) for x in lines), '.3f')} in {worst and worst.seed}")
            if own:
                # 15 m/s2 downward wherever the goal is a third of a metre and more below the middle
                deep = [
                    (s.seed, t)
                    for s in starts
                    for t in range(1, s.go)
                    if s.goal(t)[1] <= s.rows[t - 1][6] - 1 / 3 - 1e-9 and s.rows[t][1] == 0 and s.rows[t][3] != -15.0
                ]
                if deep:
                    red.append(f"{case} {band}: not the whole pull downward in {deep[:5]}")
            if case == "lift":
                turned = [s.seed for s in starts if " turned true " not in s.line]
                print(f"CASE lift band {band} let go without a turn in 180 steps: {turned}")
                for s in starts:
                    turns = [t for t in range(60, s.go) if s.rows[t][9] <= 0 < s.rows[t - 1][9] and not s.floor[t]]
                    if (turns != [s.go - 1]) if s.seed not in turned else (turns or s.go != 240):
                        red.append(f"lift {s.seed} {band}: let go at {s.go}, turns {turns}")
            for key in ("thin", "reach_cm"):
                worst = max(starts, key=lambda s: value(s.line, key), default=None)
                if worst and not worst.torn and value(worst.line, "pictures") <= worst.last:
                    pictures.append((n + 100 * worst.arm.endswith("A") + 1000 * worst.flat) * 1000 + int(worst.seed))
    for band in "BA":
        for word in ("decides", "the page's stop at the floor", "control"):
            missed = [c for (c, b), (w, good) in verdicts.items() if b == band and w == word and not good]
            print(f"VERDICT band {band} ({word}): {'every limit kept' if not missed else 'MISSED in ' + ', '.join(missed)}")
    print("PICTURES", *sorted(set(pictures)))
elif job == "still":
    print("RECKONED times count from the step in which the goal stands, the 20th; speed after 2 s: the largest level speed in steps 120 to 176, after 5 s: in the last 56")
    print("RECKONED loss of a step: change of the level speed not made by the pull, along the speed before it, over that speed; from 0.05 m/s on; a class has the sum of loss v v over the sum of v v")
    STANDS = 19
    for arm, starts in arms.items():
        two, five, classes = [], [], {}
        curve = [[] for _ in range(11)]
        for s in starts:
            r = s.rows
            assert len(r) == STANDS + 1 + 300 and s.goal(STANDS)[0] == s.goal(len(r) - 1)[0] != s.goal(STANDS - 1)[0]
            speed = [math.hypot(q[8], q[10]) for q in r]
            past = [(q[5] - s.goal(STANDS)[0]) * 100 for q in r]
            aside = [(q[7] - value(s.line, "goal_z")) * 100 for q in r]
            two.append(max(speed[STANDS + 120 : STANDS + 177]))
            five.append(max(speed[-56:]))
            for n, kept in enumerate(curve):
                kept.append((past[STANDS + 30 * n], speed[STANDS + 30 * n]))
            # the farthest point of every swing, past the goal (+) or before it (-)
            ends = [round(past[t - 1], 1) for t in range(STANDS + 1, len(r)) if r[t][8] * r[t - 1][8] < 0]
            for t in range(1, len(r)):
                v = (r[t - 1][8], r[t - 1][10])
                if math.hypot(*v) >= 0.05:
                    lost = -sum(((b - a) / DT - p) * a for a, b, p in zip(v, (r[t][8], r[t][10]), (r[t][2], r[t][4])))
                    where = ("on the floor" if s.floor[t - 1] and s.floor[t] else "off it"), int(r[t - 1][6] * 100 // 3) * 3
                    classes.setdefault(where, []).append((lost, v[0] ** 2 + v[1] ** 2))
            print(
                f"STILL {arm} {s.seed} after_2s {two[-1]:.3f} after_5s {five[-1]:.3f} m/s; swings end at cm {ends[:14]} ({len(ends)}); past the goal at most {max(past[STANDS:]):.1f},"
                f" beside at most {max(map(abs, aside)):.1f} cm; off the floor {s.floor.count(False)} of {len(r)} steps; torn {len(s.torn)} {s.torn[:6]}; reach_cm {value(s.line, 'reach_cm'):.2f}"
            )
            print(f"COURSE {arm} {s.seed} every 0.5 s (past the goal cm, beside cm, height cm, level m/s):", *(f"({past[t]:.1f}, {aside[t]:.1f}, {r[t][6] * 100:.1f}, {speed[t]:.2f})" for t in range(STANDS, len(r), 30)))
        print(
            f"CASE {arm} after 2 s {spans('m/s', two, '.3f')}, over 0.3 in {sum(v > 0.3 for v in two)} of {len(starts)}; after 5 s {spans('m/s', five, '.3f')};"
            f" torn starts {sum(bool(s.torn) for s in starts)}; {spans('reach_cm', (value(s.line, 'reach_cm') for s in starts))}; cut speeds {sum(int(value(s.line, 'cut')) for s in starts)}"
        )
        for (where, low), kept in sorted(classes.items()):
            each = sorted(a / b for a, b in kept)
            print(f"LOSS {arm} {where}, middle {low} to {low + 3} cm: {sum(a for a, _ in kept) / sum(b for _, b in kept):.2f} 1/s, middle half of the steps {each[len(each) // 4]:.2f} to {each[len(each) * 3 // 4]:.2f}, {len(kept)} steps")
        print(f"CASE {arm} mean over the starts every 0.5 s (distance cm, level m/s):", *(f"({sum(abs(a) for a, _ in c) / len(c):.1f}, {sum(b for _, b in c) / len(c):.2f})" for c in curve))
else:
    plain = {line.split()[2]: line for line in runs if line.startswith(f"RUN held-a{band} ")}
    highest = lambda s: max(r[6] for r in s.rows[: s.land])
    for arm, starts in arms.items():
        roof = value(arms[f"pump-{band}"][0].line, "roof_m")
        ended = []
        for s in starts:
            up = [s.goal(t)[1] > 0 for t in range(s.go)]
            lifts = sum(b and not a for a, b in zip(up, up[1:]))
            lands = sum(b and not a for a, b in zip(s.floor[: s.go], s.floor[1 : s.go]))
            over = max(top_of(r[6], r[9]) for r in s.rows[: s.go]) - roof
            # the fade worked out from the rows, beside the program's own count of it
            fades = [
                t
                for t in range(1, s.go)
                if arm.startswith("pump")
                and s.rows[t][3] >= 0
                and pull(s.goal(t), s.rows[t - 1][5:8], s.rows[t - 1][8:11], s.rows[t - 1][0], band)[1] > 0
                and top_of(s.rows[t - 1][6], s.rows[t - 1][9]) > roof - 0.01
            ]
            first = value(s.line, "first_faded")
            if (len(fades), fades[0] if fades else None) != (value(s.line, "faded"), first):
                red.append(f"{arm} {s.seed}: the fade {fades[:1]} {len(fades)}, printed {first} {value(s.line, 'faded')}")
            leaves = next((t for t, g in enumerate(up) if not g), s.go)
            until = min([leaves, *fades[:1]])
            other = (places / f"held-a{band}-{s.seed}.f64").read_bytes()
            equal = other[: until * FULL] == s.raw[: until * FULL] and other[: (until + 1) * FULL] != s.raw[: (until + 1) * FULL]
            now, before = s.rows[s.go - 1], s.rows[s.go - 2]
            turned = " turned true " in s.line
            right = s.go == 780 if not turned else 600 <= s.go and now[9] <= 0 < before[9] and not s.floor[s.go - 1]
            early = any(
                s.rows[t][9] <= 0 < s.rows[t - 1][9] and not s.floor[t] for t in range(599, s.go - 1)
            )
            print(
                f"HAND {arm} {s.seed} highest_cm {highest(s) * 100:.2f} by_itself_over_the_roof_cm {over * 100:+.2f} lifts {lifts} landings {lands}"
                f" faded {len(fades)} as_arm_a_until {until} {'(fade)' if [until] == fades[:1] else '(goal)'} let_go {s.go} turned {turned}"
            )
            ended.append((highest(s), lifts, lands, len(fades)))
            if not equal or not right or early or s.seed not in plain:
                red.append(f"{arm} {s.seed}: as arm a {equal}, the release {right and not early}")
            if min(lifts, lands) < 5 or arm.startswith("pump") and not fades:
                red.append(f"{arm} {s.seed}: lifts {lifts} landings {lands} fades {len(fades)}")
        top = max(e[0] for e in ended)
        print(f"HEIGHT {arm} highest_cm {top * 100:.2f}, without the rule it was {(roof + 0.004) * 100:.2f}")
        if arm.startswith("free"):
            low = sum(e[0] <= roof for e in ended)
            if low:
                red.append(f"the control stays under the roof in {low} starts: the arm says nothing")
        else:
            print(f"LIMIT {arm} height: {'kept' if top <= roof + 0.004 else 'MISSED'}")

for line in text:
    if line.startswith("RED"):
        red.append(line)
if not runs:
    red.append("nothing was run")
print("SUMMARY", "NOT TO BE READ: " + "; ".join(red) if red else "checks held")
assert math.isfinite(sum(value(line, "free") for line in runs))
sys.exit(bool(red))
