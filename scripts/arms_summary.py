#!/usr/bin/env python3
# Temporary: reads the rows of the pulls along the floor and under it, of the goal that goes to the
# side and stands there, of the body let go low and fast, of the hand in time with the body, of the
# body slowed along its way, or of the falls from several heights.
# usage: arms_summary.py <drag-flat|drag-both|still|low|swing-60|swing-55|swing-50|pump|brake|fall|press|mix-60|mix-55|mix-50|mix(a|b|c|d)-(60|55|50)|part-55|part-50|cause-NAME> <log> <places>
import array
import ast
import math
import pathlib
import re
import struct
import sys

job, log, places = sys.argv[1], *map(pathlib.Path, sys.argv[2:4])
assert job in ("drag-flat", "drag-both", "still", "low", "swing-60", "swing-55", "swing-50", "pump", "brake", "fall", "press", "mix-60", "mix-55", "mix-50", "part-55", "part-50") or re.fullmatch(r"mix[a-d]-(60|55|50)|cause-[a-z0-9]+(-sub2|-dt120)?", job)
job, _, part = job.partition("-")
# one arm of the helps together alone, 100 starts
ALONE = {"mixa": "soft-v15-W", "mixb": "soft-v15-free-A", "mixc": "pump-free-A", "mixd": "soft-v15-A"}.get(job)
job = "alone" if ALONE else job
# the lists with a hand in time with the body
HANDS = ("pump", "swing", "mix", "alone", "part", "cause")
# the band of a drag: "W" is the damping whole at every height, up and down too
OWN = "W" if part == "both" else "A"
text = log.read_text(encoding="utf-8").splitlines()
runs = [line for line in text if line.startswith("RUN ")]
red = []

# the definitions of a landing, a tear and the limit are those of the other lists, not a copy
tree = ast.parse(pathlib.Path(__file__).with_name("run2_summary.py").read_text(encoding="utf-8"))
names = ("value", "landing", "apart", "fall_within")
found = [node for node in tree.body if isinstance(node, ast.FunctionDef) and node.name in names]
assert [node.name for node in found] == list(names)
exec(compile(ast.Module(found, []), "run2_summary.py", "exec"))

BANDS = {"A": (0.018, 0.068), "B": (0.010, 0.040), "W": (-2.0, -1.0), "P": (0.018, 0.068), "Q": (0.018, 0.068)}
# how far the damping up and down is moved from that of the band to the whole one
PART = {"P": 1 / 3, "Q": 2 / 3}
# how many steps stand for one of 1/60 s; the courses along the floor (DT) are never finer
PARTS = {"dt120": 2, "dt240": 4}.get(part.split("-")[-1], 1) if job == "cause" else 1
DT, G, FULL = 1 / 60, 7.6, 14 * 8


def touches(line):
    """Every touch: its step, and the speeds down before it: middle, lowest particle, 12 lowest."""
    found = ast.literal_eval(re.search(r" touches (\[.*?\]) from ", line)[1])
    assert all(len(speeds) == 3 for _, speeds in found), line
    return found


def say_touches(arm, seed, rows, line, soon=19):
    """One line for all touches, each beside the rows and with the torn steps of its 20 steps."""
    floor = [r[11] == 1.0 for r in rows]
    found = touches(line)
    # the body may begin off the floor (lifted): then the first landing has no row before it
    wanted = [t for t in range(1, len(rows)) if floor[t] and not floor[t - 1]]
    if [t for t, _ in found if t > 0] != wanted or any(t and s[0] != -rows[t - 1][9] for t, s in found):
        red.append(f"{arm} {seed}: other touches than in the rows")
    told = [
        f"{t}:{s[0]:.2f}/{s[1]:.2f}/{s[2]:.2f}/{sum(r[12] == 1.0 for r in rows[t : t + soon + 1])}" for t, s in found
    ]
    print(f"TOUCHES {arm} {seed} (step:speed down of the middle/of the lowest/of the 12 lowest/torn steps of the 20 from it on) {' '.join(told)}")
    return found


def smooth(z, low, high):
    u = min(1.0, max(0.0, (z - low) / (high - low)))
    return u * u * (3 - 2 * u)


def top_of(m, u):
    """The height the middle reaches by itself."""
    return m + max(u, 0.0) ** 2 / (2 * G)


def damping(z, band):
    """The share of the damping up and down for the lowest places at the mean height `z`."""
    part = PART.get(band, 0.0)
    return part + (1 - part) * smooth(z, *BANDS[band])


def pull(goal, m, u, z, band, roof=None, flat=False):
    """The three parts of the pull, from the state at the start of the step. `flat`: the level
    damping is whole at every height."""
    s = damping(z, band)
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


assert smooth(0.0, *BANDS["W"]) == 1 and pull((0, 0, 0), (0, 0, 0), (0, 1.0, 0), 0.0, "W") == [0, -6.7, 0]


assert damping(0.0, "P") == 1 / 3 and damping(0.0, "Q") == 2 / 3 and damping(0.07, "P") == 1
assert abs(damping(0.043, "Q") - 5 / 6) < 1e-12 and damping(0.03, "A") == smooth(0.03, 0.018, 0.068)


def soft_need(low, sinks, v):
    """Upward acceleration for a touch at `v`, the lowest particle at `low`: from v^2 = w^2 - 2 (a - g) l."""
    low = max(low, 0.005)
    return G + (sinks * sinks - v * v) / 2 / low


assert abs(soft_need(0.2, 2.2, 1.5) - 14.075) < 1e-12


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
    if word == "press":
        return drag_goal("low-D-h090-v10-A", k, low)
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
        after = [any(r[2:5]) for r in rows[self.go :]]
        assert self.arm.startswith("soft") or not any(after), line
        if not any(rows[self.go - 1][2:5]):
            # the last pull is 0 only where the limit of the height has taken an upward pull away whole
            r = rows[self.go - 2]
            assert job in HANDS and value(line, "roof_m") > 0, line
            assert r[6] < value(line, "goal_m") and top_of(r[6], r[9]) >= value(line, "roof_m"), line
        if let_go is not None:
            self.land = landing(self.floor, self.go)
            assert self.land is not None, line
            _, self.pull, self.fall, self.over = apart(self.torn, 0, self.land)

    def goal(self, t):
        x, z = value(self.line, "goal_x"), value(self.line, "goal_z")
        if job not in HANDS:
            if job == "press" and self.arm.startswith("press"):
                # it stays where it was before the middle came down to 0.09 m
                stop = next((k for k in range(180, self.go) if self.rows[k - 1][6] <= 0.09), self.go)
                t = min(t, stop - 1)
            way, high = drag_goal(self.arm, t + 1, value(self.line, "goal_y"))
            return (x + way * value(self.line, "dir_x"), high, z + way * value(self.line, "dir_z"))
        return (x, self.goals()[t], z)

    def goals(self):
        """The height of the goal in every step of a hand in time with the body, worked out from the
        rows: the page's goes 0.05 m a step and comes down only over a body that sinks off the floor."""
        if not hasattr(self, "high"):
            up, at, self.high = value(self.line, "goal_m"), 0.0, []
            for t in range(self.go):
                sinks = t > 0 and self.rows[t - 1][9] < 0
                if self.arm.startswith("jump"):
                    at = 0.0 if sinks else up
                elif sinks and not self.floor[t - 1]:
                    at = max(0.0, at - 0.05 / PARTS)
                else:
                    at = min(up, at + 0.05 / PARTS)
                self.high.append(at)
        return self.high

    def first_steps(self):
        """The steps after which the body is on the floor and before which it was not."""
        if not hasattr(self, "down"):
            self.down = [k for k in range(1, len(self.floor)) if self.floor[k] and not self.floor[k - 1]]
        return self.down

    def softened(self):
        """The steps of a soft landing and the acceleration asked for, from the rows and pictures."""
        v, on, found = int(self.arm.split("-")[1][-2:]) / 10, False, {}
        for t in range(1, len(self.rows)):
            sinks = -self.rows[t - 1][9]
            if self.floor[t - 1] or sinks <= 0:
                on = False
                continue
            need = soft_need(self.lowest[t - 1], sinks, v)
            on = on or need >= 10
            if on:
                found[t] = min(15.0, max(0.0, need))
        return found

    def differ(self):
        """The largest difference of a kept pull from the one worked out from the row before, and of
        the kept share from the height in it."""
        roof = value(self.line, "roof_m") if job in HANDS else None
        soft, most = {}, 0.0
        if self.arm.startswith(("soft", "press-15")):
            raw = array.array("f", (places / f"{self.arm}-{self.seed}.f32").read_bytes())
            assert len(raw) == 750 * len(self.rows), self.line
            # the height under which 95 % of the particles are: the 238th of 250 from below
            self.high95 = [sorted(raw[750 * t + 1 : 750 * (t + 1) : 3])[237] for t in range(len(self.rows))]
            self.lowest = [min(raw[750 * t + 1 : 750 * (t + 1) : 3]) / 100 for t in range(len(self.rows))]
            assert any(self.floor) and self.floor == [low < 0.01 for low in self.lowest], self.line
            soft = self.soft = self.softened()
            printed = next(x for x in text if x.startswith(f"SOFT {self.arm} {self.seed} "))
            assert [int(n) for n in re.findall(r"\((\d+), ", printed)] == list(soft), self.line
        for t in range(1, len(self.rows) if soft else self.go):
            r = self.rows[t - 1]
            wanted, share = [0.0] * 3, 0.0
            if t < self.go:
                wanted = pull(self.goal(t), r[5:8], r[8:11], r[0], self.arm[-1], roof or None, self.flat)
                share = damping(r[0], self.arm[-1])
            if self.arm.startswith("nodown") and not self.floor[t - 1]:
                wanted[1] = max(0.0, wanted[1])
            # the pressing hand is spared from the way down on, the hand in time with the body always
            if "-free-" in self.arm and any((job in HANDS or k >= 180) and k < t <= k + 19 for k in self.first_steps()):
                wanted[1] = max(0.0, wanted[1])
            if t in soft:
                wanted[1] = max(wanted[1], soft[t])
            most = max(most, abs(share - self.rows[t][1]), *(abs(a - b) for a, b in zip(wanted, self.rows[t][2:5])))
        return most


arms = {}
for line in runs:
    if job != "brake" and not line.startswith(("RUN held-", "RUN five-")):
        start = Start(line)
        arms.setdefault(start.arm, []).append(start)
CASES = [f"drag-{k}-h{h}-t{t}" for k in "JS" for h in ("000", "085", "170") for t in ("03", "06", "10")]
CASES += ["drag-R-h085-t15", "under-t03", "under-t06", "under-t10", "press", "lift"]
assert len(CASES) == 24
if job == "drag":
    wanted = {f"{c}-{OWN}": 100 for c in CASES}
elif job == "low":
    LOW = [f"low-{k}-h{h}-v{v}-A" for k, hs, vs in (("L", ("260", "320", "370"), ("10", "20", "30")), ("D", ("090", "150", "200"), ("10", "20", "26"))) for h in hs for v in vs]
    assert len(set(LOW)) == 18
    wanted = dict.fromkeys(LOW, 10)
elif job == "still":
    wanted = dict.fromkeys(("still-n-h300-A", "still-n-h300-B", "still-f-h300-B", "still-n-h000-B"), 8)
elif job == "swing":
    SWING = ["pump-A", "pump-W", "nodown-A", "free-A", "free-W", "jump-A", *(["soft-v15-A", "soft-v18-A"] if part == "60" else [])]
    wanted = dict.fromkeys(SWING, 5)
elif job == "mix":
    wanted = dict.fromkeys(["soft-v15-W", "soft-v15-free-A", "pump-free-A", "soft-v15-A"], 5)
elif job == "part":
    wanted = {"soft-v15-P": 5, "soft-v15-Q": 5}
elif job == "cause":
    wanted = {"pump-A": 5, "soft-v15-A": 5}
    # substeps, passes, viscosity, pull toward the middle, bond between neighbours
    SETTINGS = {
        "today": (1, 4, 1.0, 58, 0.01), "sub2": (2, 4, 0.5, 58, 0.01), "sub4": (4, 4, 0.25, 58, 0.01),
        "pass8": (1, 8, 1.0, 58, 0.01), "pass16": (1, 16, 1.0, 58, 0.01), "dt120": (1, 4, 0.5, 58, 0.01),
        "dt240": (1, 4, 0.25, 58, 0.01), "gather75": (1, 4, 1.0, 75, 0.01), "gather95": (1, 4, 1.0, 95, 0.01),
        "gather85": (1, 4, 1.0, 85, 0.01), "gather85-sub2": (2, 4, 0.5, 85, 0.01), "gather85-dt120": (1, 4, 0.5, 85, 0.01),
        "gather75-sub2": (2, 4, 0.5, 75, 0.01), "gather95-sub2": (2, 4, 0.5, 95, 0.01),
        "gather75-dt120": (1, 4, 0.5, 75, 0.01), "gather95-dt120": (1, 4, 0.5, 95, 0.01),
        "visc60-dt120": (1, 4, 1.0, 58, 0.01),  # the viscosity in every second step alone
        "bond10": (1, 4, 1.0, 58, 10.0), "bond30": (1, 4, 1.0, 58, 30.0),
    }  # fmt: skip
    said = [line for line in text if line.startswith("SETTING ")]
    got = [value(line, k) for line in said for k in ("steps_a_second", "substeps", "passes", "viscosity", "gather", "bond")]
    if len(said) != 1 or any(abs(a - b) > 1e-12 for a, b in zip(got, (60 * PARTS, *SETTINGS[part]), strict=True)):
        red.append(f"another setting: {said}")
    # every run begins with a step without the viscosity, so at most one more of these per run
    smoothed = [(value(line, "without"), value(line, "with")) for line in text if line.startswith("SMOOTHED ")]
    if len(smoothed) != (part == "visc60-dt120") or any(b < 1e4 or not 0 <= a - b <= 100 for a, b in smoothed):
        red.append(f"the viscosity in other steps: {smoothed}")
    for line in text:
        if line.startswith(("SETTING ", "SMOOTHED ", "QUIET ", "REST ")):
            print(line)
elif job == "alone":
    wanted = {ALONE: 100}
elif job == "press":
    PRESS = ["press-0-A", "press-15-A", "press-0-free-A", "press-15-free-A"]
    wanted = dict.fromkeys(["low-D-h090-v10-A", *PRESS], 10)
elif job == "fall":
    wanted = {f"land-A-{cm}": 100 for cm in (62, 64, 66, 68)}
elif job == "brake":
    wanted = {}
else:
    bands = {arm[-1] for arm in arms}
    assert len(bands) == 1, bands
    band = bands.pop()
    wanted = {f"pump-{band}": 100, f"free-{band}": 10, f"jump-{band}": 10}
if {a: len(s) for a, s in arms.items()} != wanted:
    red.append(f"runs {({a: len(s) for a, s in arms.items()})}, not {wanted}")
for arm, starts in arms.items():
    if any(s.flat != (job != "still" or arm.startswith("still-f")) for s in starts):
        red.append(f"{arm}: the other damping")
# all runs of a start begin with the same places and speeds, those of the other lists too
begun = {}
for line in runs:
    begun.setdefault(line.split()[2], set()).add(re.search(r" from ([0-9a-f]{16})", line)[1])
if job != "brake" and any(len(sums) != 1 for sums in begun.values()):
    red.append(f"starts that begin in several ways: {[s for s, sums in begun.items() if len(sums) != 1]}")


def spans(word, values, form=".2f"):
    values = list(values) or [float("nan")]
    return f"{word} {min(values):{form}} mean {sum(values) / len(values):{form}} largest {max(values):{form}}"


for arm, starts in arms.items():
    if job == "fall":
        continue
    differ = max(s.differ() for s in starts)
    lines = [s.line for s in starts]
    print(f"PULL WORKED OUT {arm} {sum(s.go - 1 for s in starts)} steps, largest difference {differ:.2e} m/s2")
    # the places in the pictures are rounded to 32 bits, about 1e-8 m: 1e-3 m/s2 at 1 cm of height
    if not differ < (1e-3 if arm.startswith(("soft", "press-15")) else 1e-9):
        red.append(f"{arm}: another pull than the rule's")
    if job in ("still", "low", "press"):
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
    for s in starts:
        if job == "drag":
            say_touches(arm, s.seed, s.rows, s.line)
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
        starts = arms.get(f"{case}-{OWN}", [])
        shares = [max([0.0, *(r[1] for r in s.rows[: s.go])]) for s in starts]
        print(f"BAND {case} share of the damping up and down not 0 in {sum(map(bool, shares))} of {len(starts)}, largest {max(shares, default=0):.4f}")
        for band in OWN:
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
                    pictures.append((n + 100 * {"A": 1, "W": 2}[worst.arm[-1]] + 1000 * worst.flat) * 1000 + int(worst.seed))
    for band in OWN:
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
elif job == "press":
    for arm in PRESS:
        starts, torn = arms.get(arm, []), []
        for s in starts:
            r = s.rows
            touch = int(value(s.line, "touch"))
            if touch != next(k for k in s.first_steps() if k >= 180) or s.go != touch + 61:
                red.append(f"{arm} {s.seed}: touch {touch}, let go at {s.go}")
            if value(s.line, "differ") > 1e-12:
                red.append(f"{arm} {s.seed}: off the floor the speed is not from the pull and gravity alone")
            other = next((q for q in arms["low-D-h090-v10-A"] if q.seed == s.seed), None)
            if arm == "press-0-A" and (other is None or s.raw[: other.go * FULL] != other.raw[: other.go * FULL] or s.raw[: (other.go + 1) * FULL] == other.raw[: (other.go + 1) * FULL]):
                red.append(f"{arm} {s.seed}: not the low case up to its letting go")
            for t, speeds in say_touches(arm, s.seed, r, s.line):
                if t < 180:
                    continue
                ups = [q[3] for q in r[t : t + 20]]
                near = [q for q in s.torn if t <= q[0] < t + 20]
                following = next((k for k in s.first_steps() if k > t), len(r))
                later = [q for q in s.torn if t + 20 <= q[0] < following]
                aim = f", the middle against 1.5 + 0.20: {'kept' if speeds[0] <= 1.7 else 'MISSED'}" if arm.startswith("press-15") else ""
                print(f"PRESS {arm} {s.seed} touch {t}{'' if t == touch else ' (a later one)'} speed down {speeds[0]:.3f} lowest {speeds[1]:.3f} lowest 12 {speeds[2]:.3f}{aim}; pull up and down in the 20 steps {min(ups):+.2f} to {max(ups):+.2f}, mean {sum(ups) / len(ups):+.2f}; torn in them {near}, later {later}")
            torn.append(s.torn)
            if arm.startswith("press-15"):
                print(f"SOFT {arm} {s.seed} acts in {len(s.soft)} steps, asks for {max(s.soft.values(), default=0):.2f} m/s2 at most")
        if starts:
            print(f"ARM {arm} torn {sum(map(bool, torn))} of {len(starts)}, steps {sum(map(len, torn))}, most apart {max((q[2] for x in torn for q in x), default=0)}, whole at the end {all(not x or x[-1][0] < s.last for x, s in zip(torn, starts))}")
elif job == "fall":
    holds = True
    for arm in wanted:
        starts, tears, speeds = arms.get(arm, []), [], []
        for s in starts:
            # the touch: the first step on the floor after the letting go off it
            assert not s.floor[s.go - 1] and s.land > s.go, s.line
            speeds.append(-s.rows[s.land - 1][9])
            tears.append((s.fall, s.last))
            if s.pull or s.fall:
                print(f"TEAR {arm} {s.seed} (step, pieces, apart) pull {s.pull} fall {s.fall} let_go {s.go} touch {s.land} speed {speeds[-1]:.3f} last {s.last}")
        if starts:
            good = fall_within(tears)
            holds &= good
            rows = [r for tear, _ in tears for r in tear]
            print(
                f"FALL {arm} {spans('speed before the touch m/s', speeds, '.3f')}; {spans('middle at the letting go cm', (value(s.line, 'go_cm') for s in starts))};"
                f" torn {sum(bool(f) for f, _ in tears)} of {len(starts)}, steps {len(rows)}, most apart {max((r[2] for r in rows), default=0)};"
                f" torn in the pull {sum(bool(s.pull) for s in starts)}; {spans('reach_cm', (value(s.line, 'reach_cm') for s in starts))};"
                f" this goal {'kept' if good else 'OVER THE LIMIT'}, it and all lower ones {'kept' if holds else 'not'}"
            )
elif job == "brake":
    STEPS = 60
    WORDS = [f"brake-{w}-v{v}" for w in ("floor", "air", "land") for v in (2, 3, 4)]
    wanted = {**dict.fromkeys(WORDS, 100), **{f"weak-air-v{v}": 10 for v in (2, 3, 4)}}
    kinds = {}
    for line in runs:
        kinds.setdefault(line.split()[1], []).append(line)
    if {a: len(x) for a, x in kinds.items()} != wanted:
        red.append(f"runs {({a: len(x) for a, x in kinds.items()})}, not {wanted}")
    for arm in wanted:
        ways, tears, limit = [], ([], []), {"way": [], "back": []}
        most = 12.0 if arm.startswith("weak") else 15.0
        lines = kinds.get(arm, [])
        differ = 0.0
        for line in lines:
            seed, at = line.split()[2], int(value(line, "at"))
            rows = list(struct.iter_unpack("<14d", (places / f"{arm}-{seed}.f64").read_bytes()))
            assert len(rows) == int(value(line, "compared")) and value(line, "most") >= 1, line
            floor = [r[11] == 1.0 for r in rows]
            # the first step after which the body is on the floor, then the brake
            if at != (floor.index(True) + 1 if "-land-" in arm else 0):
                red.append(f"{arm} {seed}: slowed from step {at}")
            x, z, u, w = (value(line, k) for k in ("from_x", "from_z", "speed_x", "speed_z"))
            if at and (x, z, u, w) != (rows[at - 1][5], rows[at - 1][7], rows[at - 1][8], rows[at - 1][10]):
                red.append(f"{arm} {seed}: another state before the brake")
            v0 = math.hypot(u, w)
            asked = int(arm[-1])
            # at the start as given; before a landing the drops' own unevenness changes it, and the
            # largest speed per axis takes some away where it cuts
            under = 0.2 if value(line, "cut") else 0.1
            if not (asked - under <= v0 <= asked + 0.1 if at else abs(v0 - asked) <= 1e-6):
                red.append(f"{arm} {seed}: {v0} m/s before the brake")
            before = [(u, w), *((r[8], r[10]) for r in rows[at : at + STEPS])]
            for t, r in enumerate(rows):
                a = (0.0, 0.0)
                if at <= t < at + STEPS:
                    v = before[t - at]
                    size = math.hypot(*v)
                    a = tuple(-c / size * min(most, 60 * size) if size else 0.0 for c in v)
                differ = max(differ, abs(r[2] - a[0]), abs(r[3]), abs(r[4] - a[1]))
            slowed = rows[at : at + STEPS]
            way = max(((r[5] - x) * u + (r[7] - z) * w) / v0 for r in slowed)
            back = min((r[8] * u + r[10] * w) / v0 for r in slowed)
            for key, got, near in (("way_cm", way * 100, 6e-5), ("least_m_per_s", back, 6e-6), ("allowed_cm", v0 * v0 / 0.3, 6e-5)):
                if abs(value(line, key) - got) > near:
                    red.append(f"{arm} {seed}: {key} {value(line, key)}, from the rows {got}")
            torn = [int(n) for n in re.findall(r"\d+", re.search(r"torn_steps \[(.*?)\] ", line)[1])]
            sizes = [(int(a), int(b)) for a, b in re.findall(r"\((\d+), (\d+)\)", re.search(r"torn_sizes \[(.*?)\] let_go", line)[1])]
            assert torn == [t for t, r in enumerate(rows) if r[12] == 1.0] and len(torn) == len(sizes), line
            found = [(t, *s) for t, s in zip(torn, sizes)]
            say_touches(arm, seed, rows, line)
            if any(q[0] < at for q in found):
                red.append(f"{arm} {seed}: torn before the brake")
            for part_of, tear in zip(tears, ([q for q in found if q[0] < at + STEPS], [q for q in found if q[0] >= at + STEPS])):
                part_of.append((tear, len(rows) - 1))
            if found:
                print(f"TEAR {arm} {seed} (step, pieces, apart) {found} brake from {at}, last {len(rows) - 1}")
            ways.append((way * 100, way / (v0 * v0 / 30), v0, seed))
            limit["way"].append(way <= v0 * v0 / 30)
            limit["back"].append(back >= -0.05)
            if value(line, "differ") > 1e-12:
                red.append(f"{arm} {seed}: off the floor the speed is not from the brake and gravity alone")
        if not lines:
            continue
        print(f"PULL WORKED OUT {arm} largest difference {differ:.2e} m/s2")
        if not differ < 1e-9:
            red.append(f"{arm}: another brake than the rule's")
        share = max(ways, key=lambda x: x[1])
        # a point slowed steadily by a comes v0^2 / (2 a) far
        print(
            f"WAY {arm} {len(lines)} starts, {spans('cm', (x[0] for x in ways))}; {spans('of u^2/30', (x[1] for x in ways), '.4f')} in {share[3]}; {spans('speed before it', (x[2] for x in ways), '.3f')};"
            f" steady slowing that gives the way: least {min(x[2] ** 2 / 2 / (x[0] / 100) for x in ways):.2f} m/s2"
        )
        if "-land-" in arm:
            low = [x for x in ways if x[2] < int(arm[-1]) - 0.1]
            print(f"BEFORE {arm} least {min(x[2] for x in ways):.3f} m/s, under the asked speed by more than 0.1 in {len(low)} starts {[x[3] for x in low]}")
        if arm.startswith("weak"):
            if any(limit["way"]):
                red.append(f"{arm}: the weaker brake keeps the way in {sum(limit['way'])} starts, the case is too weak")
        else:
            print(f"LIMIT {arm} way: {'kept' if all(limit['way']) else 'MISSED in ' + str(limit['way'].count(False))}")
            print(f"LIMIT {arm} never back over 0.05 m/s: {'kept' if all(limit['back']) else 'MISSED in ' + str(limit['back'].count(False))}")
            for word, part_of in zip(("under the brake", "after it"), tears):
                rows = [q for tear, _ in part_of for q in tear]
                print(f"LIMIT {arm} torn {word}: {sum(bool(f) for f, _ in part_of)} starts, {len(rows)} steps, most apart {max((q[2] for q in rows), default=0)}: {'kept' if fall_within(part_of) else 'MISSED'}")
        print(f"ALSO {arm} {'; '.join(spans(k, (value(x, k) for x in lines), '.3f') for k in ('least_m_per_s', 'after_cm', 'ahead_cm', 'reach_cm'))}; cut {sum(int(value(x, 'cut')) for x in lines)}; not at rest in 5 s {sum(value(x, 'rest') is None for x in lines)}")
else:
    # the touch step and the 19 after it
    AWAY, SOON = 8 * PARTS, 20 * PARTS - 1
    plain = {(line.split()[1][-1], line.split()[2]): line for line in runs if line.startswith("RUN held-a")}
    classes = {}
    for arm, starts in arms.items():
        band = arm[-1]
        roof = next(value(s.line, "roof_m") for a in arms if a[-1] == band and not a.startswith("free") for s in arms[a])
        ended, behind, pressed = [], [], []
        if job in ("swing", "mix", "alone", "part", "cause"):
            of = [max(r[6] for r in struct.iter_unpack("<14d", (places / f"held-a{b}-{seed}.f64").read_bytes())) for b, seed in plain if b == band]
            if len(of) != len(starts) or abs(max(of) - 0.004 - roof) > 1e-12:
                red.append(f"{arm}: the limit of the height {roof} is not from the {len(of)} arms a")
        for s in starts:
            r, high = s.rows, s.goals()
            own = value(s.line, "roof_m")
            if own != (0 if arm.startswith("free") else roof):
                red.append(f"{arm} {s.seed}: the limit {own}")
            # a lift: from a landing or the beginning to the next time off the floor
            lifts = sum(a and not b for a, b in zip([True, *s.floor[: s.go - 1]], s.floor[: s.go]))
            lands = [t for t in range(AWAY, len(r)) if s.floor[t] and not any(s.floor[t - AWAY : t])]
            over = max(top_of(q[6], q[9]) for q in r[: s.go]) - roof
            # the fade worked out from the rows, beside the program's own count of it
            fades = [
                t
                for t in range(1, s.go)
                if own
                and pull(s.goal(t), r[t - 1][5:8], r[t - 1][8:11], r[t - 1][0], band)[1] > 0
                and top_of(r[t - 1][6], r[t - 1][9]) > own - 0.01
            ]
            first = value(s.line, "first_faded")
            if (len(fades), fades[0] if fades else None) != (value(s.line, "faded"), first):
                red.append(f"{arm} {s.seed}: the fade {fades[:1]} {len(fades)}, printed {first} {value(s.line, 'faded')}")
            if arm.startswith("jump"):
                until = min([next((t for t, g in enumerate(high) if g == 0), s.go), *fades[:1]])
                other = (places / f"held-a{band}-{s.seed}.f64").read_bytes()
                if other[: until * FULL] != s.raw[: until * FULL] or other[: (until + 1) * FULL] == s.raw[: (until + 1) * FULL]:
                    red.append(f"{arm} {s.seed}: not as arm a until step {until}")
            now, before = r[s.go - 1], r[s.go - 2]
            turned = " turned true " in s.line
            right = s.go == 780 * PARTS if not turned else 600 * PARTS <= s.go and now[9] <= 0 < before[9] and not s.floor[s.go - 1]
            early = any(r[t][9] <= 0 < r[t - 1][9] and not s.floor[t] for t in range(600 * PARTS - 1, s.go - 1))
            if not right or early or (band, s.seed) not in plain:
                red.append(f"{arm} {s.seed}: the release {right and not early}")
            top = max(q[6] for q in r[: s.land])
            print(
                f"HAND {arm} {s.seed} highest_cm {top * 100:.2f} by_itself_over_the_roof_cm {over * 100:+.2f} goal_cm {min(high[20 * PARTS :]) * 100:.0f} to {max(high) * 100:.0f} lifts {lifts} landings {len(lands)}"
                f" faded {len(fades)} let_go {s.go} turned {turned}{'' if lifts >= 5 else ': under 5 lifts, says nothing about swinging'}"
            )
            steps = {q[0] for q in s.torn}
            behind += [math.dist(s.goal(t), r[t][5:8]) * 100 for t in range(s.go)]
            pressed += [min((r[k][3] for k in range(t + 1, min(t + SOON + 1, s.go))), default=0.0) for t in lands if t < s.go]
            told = []
            for t in lands:
                speed, tear = -r[t - 1][9], any(k in steps for k in range(t, t + SOON + 1))
                told.append(f"{t}:{speed:.2f}{'!' if tear else ''}")
                classes.setdefault((arm, "held" if t < s.go else "let go", int(speed * 10 + 1e-9)), []).append(tear)
                if arm.startswith("soft"):
                    aim = int(arm.split("-")[1][1:]) / 10
                    began = next((k for k in range(t, 0, -1) if k not in s.soft), 0) + 1
                    height = (r[t - 1][6] - s.lowest[t - 1]) * 100
                    print(f"SOFT {arm} {s.seed} touch {t} {'held' if t < s.go else 'let go'} speed {speed:.3f} aim {aim} {'kept' if speed <= aim + 0.20 else 'MISSED'}; on for {t + 1 - began} steps, asked at most {max((s.soft[k] for k in range(began, t + 1)), default=0):.1f}; middle over the lowest particle {height:.1f} cm")
            if hasattr(s, "high95") and job in HANDS:
                flat = [min(s.high95[t : t + 40 * PARTS + 1]) for t in lands if t < s.go]
                print(f"FLAT {arm} {s.seed} lowest height of the body (95 %) in the 40 steps after a landing while held, cm: {' '.join(f'{h:.1f}' for h in flat)}")
            if job == "cause":
                raw = array.array("f", (places / f"{arm}-{s.seed}.f32").read_bytes())
                assert len(raw) == 750 * len(r), s.line
                sizes = {q[0]: q[2] for q in s.torn}
                def cause(word, rows, parts, landings):
                    """One line for every landing in `rows`, of which `parts` stand for 1/60 s and
                    each stands for so many of the run's own steps."""
                    own = PARTS // parts
                    for t in landings:
                        window = range(t, min(t + 20 * parts, len(rows)))
                        off = [sizes[k * own + own - 1] for k in window if rows[k][12] == 1.0]
                        wide = []
                        for k in range(t, min(t + 40 * parts, len(rows))):
                            x, z, at = rows[k][5] * 100, rows[k][7] * 100, 750 * (k * own + own - 1)
                            wide.append(sorted(math.hypot(raw[n] - x, raw[n + 2] - z) for n in range(at, at + 750, 3))[237])
                        print(
                            f"{word} {part} {arm} {s.seed} touch {t} {'held' if t * own + own - 1 < s.go else 'let_go'} speed {-rows[t - 1][9]:.4f} torn {int(bool(off))}"
                            f" torn_steps {len(off)} most_apart {max(off, default=0)} gap_cm {max(rows[k][13] for k in window) * 100:.2f} half_width_cm {max(wide):.2f}"
                        )

                # for the comparison only the rows that end at a full 1/60 s, counted as at 1/60 s
                full = r[PARTS - 1 :: PARTS]
                down = [q[11] == 1.0 for q in full]
                touched = [t for t in range(8, len(full)) if down[t] and not any(down[t - 8 : t])]
                cause("CAUSE", full, 1, touched)
                print(f"CAUSE_START {part} {arm} {s.seed} held {sum((t + 1) * PARTS - 1 < s.go for t in touched)}")
                if PARTS > 1:
                    cause("FINER", r, PARTS, lands)
                elif touched != lands:
                    red.append(f"{arm} {s.seed}: the landings counted in two ways differ")
            print(f"LANDINGS {arm} {s.seed} (step:speed before it, ! = torn in the {SOON + 1} steps from it on) {' '.join(told)}")
            signs = [t for t in range(1, len(r)) if (r[t][9] > 0) != (r[t - 1][9] > 0)]
            for t in sorted(k for k in steps if k - 1 not in steps):
                q = r[t - 1] if t else r[0]
                phase = "on the floor" if q[11] else "rising" if q[9] > 0 else "falling"
                since = min((t - k for k in lands if k <= t), default=None)
                last = min((t - k for k in signs if k < t), default=None)
                following = min((k - t for k in signs if k >= t), default=None)
                size = max(a for k, _, a in s.torn if k >= t and all(j in steps for j in range(t, k + 1)))
                print(f"TORN {arm} {s.seed} from step {t} {phase}, {'held' if t < s.go else 'let go'}, middle {q[6] * 100:.1f} cm at {q[9]:+.2f} m/s, {since} steps after a landing, the middle turned {last} steps before and turns {following} steps after, most apart {size}")
            ended.append((top, lifts))
        top = max(e[0] for e in ended)
        print(f"HEIGHT {arm} highest_cm {top * 100:.2f}, held without the rule it was {(roof + 0.004) * 100:.2f}, starts torn {sum(bool(s.torn) for s in starts)} of {len(starts)}, lifts {min(e[1] for e in ended)} to {max(e[1] for e in ended)}")
        behind.sort()
        half = len(behind) // 2
        middle = behind[half] if len(behind) % 2 else (behind[half - 1] + behind[half]) / 2
        print(f"BEHIND {arm} middle to goal while held, {len(behind)} steps: largest {behind[-1]:.2f} cm, median {middle:.2f} cm")
        print(f"PRESSED {arm} landings while held with a pull down in the {SOON} steps after the touch: {sum(q < 0 for q in pressed)} of {len(pressed)}, the lowest pull {min(pressed, default=0.0):+.2f} m/s2")
        if "-free-" in arm and min(pressed, default=0.0) < 0:
            red.append(f"{arm}: pulls down after a touch")
        if arm.startswith("free"):
            low = sum(e[0] <= roof for e in ended)
            print(f"CONTROL {arm} stays under the limit in {low} of {len(ended)} starts")
            if low and job == "pump":
                red.append(f"the control stays under the roof in {low} starts: the arm says nothing")
        else:
            print(f"LIMIT {arm} height: {'kept' if top <= roof + 0.004 else 'MISSED'}")
    for arm in arms:
        for how in ("held", "let go"):
            torn = [x for (a, h, _), kept in classes.items() if (a, h) == (arm, how) for x in kept]
            print(f"LANDED {arm} {how}: torn {sum(torn)} of {len(torn)} landings")
        torn = sum(x for (a, _, _), kept in classes.items() if a == arm for x in kept)
        if job == "alone":
            hurt = sum(bool(s.torn) for s in arms[arm])
            print(f"PASS LINE {arm}: {hurt} torn starts of {len(arms[arm])}, {torn} torn landings, {'passes' if hurt <= 1 else 'does not pass'}")
        else:
            print(f"PASS LINE {arm}: {torn} torn landings, {'0, goes on' if torn == 0 else 'does not pass'}")
    for (arm, how, tenth), torn in sorted(classes.items()):
        print(f"CLASS {arm} {how} {tenth / 10:.1f} m/s: torn {sum(torn)} of {len(torn)} landings")

for line in text:
    if line.startswith("RED"):
        red.append(line)
if not runs:
    red.append("nothing was run")
print("SUMMARY", "NOT TO BE READ: " + "; ".join(red) if red else "checks held")
assert math.isfinite(sum(value(line, "free") for line in runs))
sys.exit(bool(red))
