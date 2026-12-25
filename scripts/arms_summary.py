#!/usr/bin/env python3
# Temporary: reads the rows of the pulls along the floor and under it, of the goal that goes to the
# side and stands there, of the body let go low and fast, or of the hand in time with the body.
# usage: arms_summary.py <drag-flat|still|low|pump> <log> <places>
import ast
import math
import pathlib
import re
import struct
import sys

job, log, places = sys.argv[1], *map(pathlib.Path, sys.argv[2:4])
assert job in ("drag-flat", "still", "low", "pump")
job = job.partition("-")[0]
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
    if word == "low":
        # 2 s at one place, then level; "D" also down after another second, 3 m/s in all
        moving, v = max(0, k - 120) * DT, int(more[2][1:]) / 10
        if more[0] == "L":
            return v * moving, int(more[1][1:]) / 1000
        return v * moving, max(0.0, 0.6 - math.sqrt(9 - v * v) * max(0, k - 180) * DT)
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

assert drag_goal("low-L-h260-v20-A", 120, 0.1) == (0, 0.26) and drag_goal("low-D-h090-v26-A", 120, 0.1) == (0, 0.6)
assert abs(drag_goal("low-L-h260-v20-A", 180, 0.1)[0] - 2) < 1e-12 and drag_goal("low-D-h090-v26-A", 180, 0.1)[1] == 0.6
# 1.0 level and 2.8284 down: 0.6 - 0.4714 after 10 steps, 11 / 6 m along after 70
assert all(abs(a - b) < 1e-4 for a, b in zip(drag_goal("low-D-h090-v10-A", 190, 0.1), (70 / 60, 0.1286)))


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
        self.flat = " level_damping true " in line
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
    wanted = {f"{c}-A": 100 for c in CASES}
elif job == "low":
    LOW = [f"low-{k}-h{h}-v{v}-A" for k, hs, vs in (("L", ("260", "320", "370"), ("10", "20", "30")), ("D", ("090", "150", "200"), ("10", "20", "26"))) for h in hs for v in vs]
    assert len(set(LOW)) == 18
    wanted = dict.fromkeys(LOW, 10)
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
    if any(s.flat != (job != "still" or arm.startswith("still-f")) for s in starts):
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
    if job in ("still", "low"):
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
        starts = arms.get(f"{case}-A", [])
        shares = [max([0.0, *(r[1] for r in s.rows[: s.go])]) for s in starts]
        print(f"BAND {case} share of the damping up and down not 0 in {sum(map(bool, shares))} of {len(starts)}, largest {max(shares, default=0):.4f}")
        for band in "A":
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
            most = [max((abs(r[2 + k]) for s in starts for r in s.rows[: s.go]), default=0) for k in (0, 2)]
            print(f"CASE {case} band {band} largest pull along x and z {most[0]:.2f} {most[1]:.2f} m/s2")
            # a goal at 3 m/s above the floor asks for less than the cap; there the pull is only printed
            asked = case == "drag-S-h000-t06" or case.startswith("drag-J") and case.endswith("t06")
            if asked and min(middle_of(caps[0]), middle_of(caps[2])) < 10:
                red.append(f"{case} {band}: fewer than 10 steps at the cap, the case does not test what it is for")
            for key in (
                "fastest_m_per_s", "before_cm", "after_cm", "highest_pull_cm", "highest_after_cm", "off_floor_pull", "off_floor_after",
                "width_cm", "from_middle_cm", "from_release_cm", "beyond_cm", "behind_cm", "beside_cm",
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
    for band in "A":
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
elif job == "low":
    # the states at rest in the lists run before: the sum over the bits where it was printed, and for
    # all ten the lowest mean height and the height of the middle
    KNOWN = {
        "001": "75687164403dcbd3",
        "002": "aa560caaec1e65a9",
        "003": "84dbb8a2053de289",
        "004": "897ab314afbca18a",
        "005": "0687c2dea543b3f1",
        "006": "abf608f6157d6a1e",
        "007": "58677297190173f0",
        "008": "66a7e6a625b11db6",
    }
    RESTING = {
        "001": "z_cm 0.0000 middle_cm 8.553",
        "002": "z_cm 0.0001 middle_cm 8.538",
        "003": "z_cm 0.0000 middle_cm 8.615",
        "004": "z_cm 0.0000 middle_cm 8.616",
        "005": "z_cm 0.0000 middle_cm 8.590",
        "006": "z_cm 0.0134 middle_cm 8.610",
        "007": "z_cm 0.0000 middle_cm 8.585",
        "008": "z_cm 0.0000 middle_cm 8.625",
        "009": "z_cm 0.0000 middle_cm 8.570",
        "010": "z_cm 0.0000 middle_cm 8.565",
    }
    resting = {line.split()[1]: line.partition(" s [")[0].split(" ", 2)[2] for line in text if line.startswith("REST ")}
    if not resting or any(resting[seed] != RESTING[seed] for seed in resting):
        red.append("another state at rest than in the lists run before")
    print("RECKONED slide: the largest level way of the middle after the letting go, along its direction then, less v0 times the fall time, over v0")
    print("RECKONED loss of a step: change of the level speed not made by the pull, along the speed before it, over that speed; a class has the sum of loss v v over the sum of v v; on the floor before and after the step")
    everything, covered, losses = [], [], {}

    def three(word, values, form=".3f"):
        values = sorted(values)
        return f"{word} {values[0]:{form}} {middle_of(values):{form}} {values[-1]:{form}}"

    for arm in LOW:
        kept = []
        for s in arms.get(arm, []):
            r, go = s.rows, s.go
            if s.seed in KNOWN and KNOWN[s.seed] != re.search(r" from ([0-9a-f]{16})", s.line)[1]:
                red.append(f"{arm} {s.seed}: another state at rest")
            # the step of the letting go, from the rows and the wanted course
            high = int(arm.split("-")[2][1:]) / 1000
            level = arm.startswith("low-L")
            right = 180 if level else next((t for t in range(180, 300) if r[t - 1][6] <= high), 300)
            reached = level or r[go - 1][6] <= high
            if go != right or f" reached {str(reached).lower()} " not in s.line:
                red.append(f"{arm} {s.seed}: let go at {go}, not {right}")
            slow = [s.floor[t] and math.hypot(*r[t][8:11]) < 0.10 for t in range(len(r))]
            rest = next((t for t in range(go + 14, len(r)) if all(slow[t - 14 : t + 1])), None)
            if value(s.line, "rest") != (None if rest is None else rest - go):
                red.append(f"{arm} {s.seed}: at rest at {rest}")
            last = len(r) - 1 if rest is None else rest
            (x, h, z), (ux, uy, uz) = r[go - 1][5:8], r[go - 1][8:11]
            v0 = math.hypot(ux, uz)
            course = [((q[5] - x) * ux + (q[7] - z) * uz) / v0 for q in r[go : last + 1]]
            fall = (uy + math.sqrt(uy * uy + 2 * G * max(0.0, h - 0.085))) / G
            far = max(0.0, *course)
            slide = (far - v0 * fall) / v0
            for key, got, near in (("fall_s", fall, 6e-6), ("slide_s", slide, 6e-6), ("way_cm", course[-1] * 100, 6e-4), ("largest_way_cm", far * 100, 6e-4), ("v0_m_per_s", v0, 6e-5)):
                if abs(value(s.line, key) - got) > near:
                    red.append(f"{arm} {s.seed}: {key} {value(s.line, key)}, from the rows {got}")
            touch = 0 if s.floor[go - 1] else next(t for t in range(go, len(r)) if s.floor[t]) - go + 1
            for t in range(1, last + 1):
                v = (r[t - 1][8], r[t - 1][10])
                speed = math.hypot(*v)
                if speed >= 0.3 and s.floor[t - 1] and s.floor[t]:
                    lost = -sum(((b - a) / DT - p) * a for a, b, p in zip(v, (r[t][8], r[t][10]), (r[t][2], r[t][4])))
                    how = "after the hand" if t >= go else "under the hand"
                    fast = "0.3 to 1" if speed < 1 else "1 to 2" if speed <= 2 else "over 2"
                    up = "under 10" if r[t - 1][6] < 0.10 else "10 to 15" if r[t - 1][6] <= 0.15 else "over 15"
                    losses.setdefault((how, fast, up), []).append((lost, speed * speed))
            tears = [[q for q in s.torn if (q[0] < go) == pulled] for pulled in (True, False)]
            kept.append((slide, h, v0, uy, fall, far, course[-1], touch, last - go + 1))
            covered.append(v0 > 2 and h < 0.10)
            everything.append((slide, arm, s.seed, h, v0))
            print(
                f"LOW {arm} {s.seed} let_go {go} reached {reached} height_cm {h * 100:.2f} v0 {v0:.3f} up {uy:+.3f} m/s on_floor {s.floor[go - 1]} fall_s {fall:.4f}"
                f" fall_way_cm {v0 * fall * 100:.1f} way_cm {course[-1] * 100:.1f} largest_way_cm {far * 100:.1f} slide_s {slide:.4f} touch {touch} end {last - go + 1} rest {rest is not None}"
                f" torn_pull {len(tears[0])} most_apart {max((q[2] for q in tears[0]), default=0)} torn_after {len(tears[1])} most_apart {max((q[2] for q in tears[1]), default=0)} cut {int(value(s.line, 'cut'))}"
            )
            if value(s.line, "differ") > 1e-12:
                red.append(f"{arm} {s.seed}: off the floor the speed is not from the pull and gravity alone")
        if kept:
            c = list(zip(*kept))
            print(
                f"CELL {arm} {len(kept)} starts, smallest, middle, largest: {three('slide_s', c[0], '.4f')}; {three('height_cm', [v * 100 for v in c[1]], '.2f')}; {three('v0', c[2])}; {three('up', c[3])};"
                f" {three('fall_s', c[4], '.4f')}; {three('largest_way_cm', [v * 100 for v in c[5]], '.1f')}; {three('way_cm', [v * 100 for v in c[6]], '.1f')}; {three('touch', c[7], '.0f')}; {three('end', c[8], '.0f')}"
            )
    for (how, fast, up), kept in sorted(losses.items()):
        each = sorted(a / b for a, b in kept)
        print(f"LOSS {how}, {fast} m/s, middle {up} cm: {sum(a for a, _ in kept) / sum(b for _, b in kept):.2f} 1/s, middle half of the steps {each[len(each) // 4]:.2f} to {each[len(each) * 3 // 4]:.2f}, {len(kept)} steps")
    for slide, arm, seed, h, v0 in sorted(everything, reverse=True)[:5]:
        print(f"LARGEST SLIDE {slide:.4f} s in {arm} {seed}, let go at {h * 100:.2f} cm with {v0:.3f} m/s")
    print(f"COVERED let go over 2 m/s and under 10 cm: {sum(covered)} starts")
    if not any(covered):
        red.append("no start was let go over 2 m/s and under 10 cm: the case asked about is not covered")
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
