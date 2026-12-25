#!/usr/bin/env python3
# Temporary: reads the rows of the level pulls on the floor or of the hand in time with the body.
# usage: arms_summary.py <drag|pump> <log> <places>
import ast
import math
import pathlib
import re
import struct
import sys

job, log, places = sys.argv[1], *map(pathlib.Path, sys.argv[2:4])
assert job in ("drag", "pump")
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


def pull(goal, m, u, z, band, roof=None):
    """The three parts of the pull, from the state at the start of the step."""
    s = smooth(z, *BANDS[band])
    a = [min(15.0, max(-15.0, 45 * (g - x) - s * 6.7 * v)) for g, x, v in zip(goal, m, u)]
    if roof is not None and a[1] > 0:
        a[1] *= 1 - smooth(top_of(m[1], u[1]), roof - 0.01, roof)
    return a


assert pull((0, 0.6, 9), (0, 0.4, 0), (0, 1.0, 0), 0.0, "A") == [0, 45 * (0.6 - 0.4), 15.0]
assert abs(pull((0, 0.6, 0), (0, 0.4, 0), (0, 1.0, 0), 0.068, "A")[1] - (9 - 6.7)) < 1e-12
assert pull((0, 0.6, 0), (0, 0.48, 0), (0, 0, 0), 0.0, "B", 0.48)[1] == 0
assert abs(pull((0, 0.6, 0), (0, 0.475, 0), (0, 0, 0), 0.0, "B", 0.48)[1] - 45 * 0.125 / 2) < 1e-9
# the cap comes before the fade; a pull down is never faded
assert abs(pull((0, 5.0, 0), (0, 0.475, 0), (0, 0, 0), 0.0, "B", 0.48)[1] - 7.5) < 1e-9
assert pull((0, 0.0, 0), (0, 0.2, 0), (0, 3.0, 0), 0.0, "B", 0.48)[1] == -9


def drag_way(kind, t):
    """How far the goal is along the path in step t (m)."""
    if kind == "J":
        return 1.5
    if kind == "S":
        return 3 * (t + 1) * DT
    part = (t + 1) % 36
    return 3 * DT * (part if part <= 18 else 36 - part)


class Start:
    def __init__(self, line):
        self.line, (self.arm, self.seed) = line, line.split()[1:3]
        self.raw = (places / f"{self.arm}-{self.seed}.f64").read_bytes()
        self.rows = rows = list(struct.iter_unpack("<14d", self.raw))
        assert len(rows) == int(value(line, "compared")), line
        torn = [int(n) for n in re.findall(r"\d+", re.search(r"torn_steps \[(.*?)\] ", line)[1])]
        sizes = [(int(a), int(b)) for a, b in re.findall(r"\((\d+), (\d+)\)", re.search(r"torn_sizes \[(.*?)\] let_go", line)[1])]
        assert torn == [t for t, r in enumerate(rows) if r[12] == 1.0] and len(torn) == len(sizes), line
        self.floor = [r[11] == 1.0 for r in rows]
        self.go, self.last = int(value(line, "let_go")), len(rows) - 1
        self.land = landing(self.floor, self.go)
        assert self.land is not None and any(rows[self.go - 1][2:5]) and not any(any(r[2:5]) for r in rows[self.go :]), line
        _, self.pull, self.fall, self.over = apart([(t, *s) for t, s in zip(torn, sizes)], 0, self.land)

    def goal(self, t):
        x, z = value(self.line, "goal_x"), value(self.line, "goal_z")
        if job == "drag":
            _, kind, high = self.arm.split("-")[:3]
            way = drag_way(kind, t)
            return (x + way * value(self.line, "dir_x"), int(high[1:]) / 1000, z + way * value(self.line, "dir_z"))
        up = value(self.line, "goal_m") if t == 0 or self.rows[t - 1][9] >= 0 else 0.0
        return (x, up, z)

    def differ(self):
        """The largest difference of a kept pull from the one worked out from the row before."""
        roof = value(self.line, "roof_m") if self.arm.startswith("pump") else None
        most = 0.0
        for t in range(1, self.go):
            r = self.rows[t - 1]
            wanted = pull(self.goal(t), r[5:8], r[8:11], r[0], self.arm[-1], roof)
            most = max(most, *(abs(a - b) for a, b in zip(wanted, self.rows[t][2:5])))
        return most


arms = {}
for line in runs:
    if not line.startswith("RUN held-a"):
        start = Start(line)
        arms.setdefault(start.arm, []).append(start)
if job == "drag":
    wanted = {f"drag-{k}-h{h}-t{t}-{b}": 100 for k in "JS" for h in ("000", "085", "170") for t in ("03", "06", "10") for b in "AB"}
    wanted |= {f"drag-R-h085-t15-{b}": 100 for b in "AB"}
else:
    bands = {arm[-1] for arm in arms}
    assert len(bands) == 1, bands
    band = bands.pop()
    wanted = {f"pump-{band}": 100, f"free-{band}": 10}
if {a: len(s) for a, s in arms.items()} != wanted:
    red.append(f"runs {({a: len(s) for a, s in arms.items()})}, not {wanted}")


def spans(word, values, form=".2f"):
    values = list(values)
    return f"{word} {min(values):{form}} mean {sum(values) / len(values):{form}} largest {max(values):{form}}"


for arm, starts in arms.items():
    differ = max(s.differ() for s in starts)
    lines = [s.line for s in starts]
    print(f"PULL WORKED OUT {arm} {sum(s.go - 1 for s in starts)} steps, largest difference {differ:.2e} m/s2")
    if not differ < 1e-9:
        red.append(f"{arm}: another pull than the rule's")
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
    if job == "drag":
        word = {"J": "control", "S": "decides", "R": "decides"}[arm.split("-")[1]]
        print(f"CASE {arm} ({word}): {'kept' if kept else 'MISSED'}")
        for key in ("fastest_m_per_s", "before_cm", "after_cm", "highest_cm", "width_cm", "from_middle_cm", "from_release_cm", "whole_run_from_middle_cm", "beyond_cm", "behind_cm", "beside_cm"):
            print(f"CASE {arm} {spans(key, (value(x, key) for x in lines))}")
        print(f"CASE {arm} largest share of the damping {max(r[1] for s in starts for r in s.rows[: s.go]):.4f}")

if job == "drag":
    for arm, starts in arms.items():
        if not arm.endswith("A"):
            continue
        other = {s.seed: s for s in arms.get(arm[:-1] + "B", [])}
        same = low = wrong = 0
        for s in starts:
            twin = other.get(s.seed)
            if twin is None:
                continue
            equal = twin.raw == s.raw
            # below 1 cm neither band gives a share, so nothing may differ
            calm = max(r[0] for r in s.rows[: s.go]) <= 0.010
            same, low, wrong = same + equal, low + calm, wrong + (calm and not equal)
        print(f"BANDS {arm[:-2]} same bytes in {same} of {len(starts)}, lowest particles never over 1 cm under the pull in {low}")
        if wrong:
            red.append(f"{arm}: the bands differ in {wrong} starts below both")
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
