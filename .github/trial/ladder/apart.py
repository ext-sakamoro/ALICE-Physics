"""Reads the five runs in which particles came away and the five that stay whole, taken apart: python3 apart.py
<directory> <visible_pieces> <commit> <run>. Red if a run does not come out as before (loose.txt) or with other bits
than without the parts, a step is missing, the parts do not add up to the speed, the drawn body's reader does not see a
second piece, or a tap on the falling body is missing. Which part is the cause is printed with its numbers, not judged."""

import hashlib
import itertools
import json
import math
import pathlib
import re
import struct
import subprocess
import sys

N, KERNEL, LEVEL = 250, 0.106, 60
here, pieces, commit, run_id = (
    pathlib.Path(sys.argv[1]),
    sys.argv[2],
    sys.argv[3],
    sys.argv[4],
)
bad = []
lines = (here / "apart.txt").read_text(encoding="utf-8").splitlines()
want = (
    (pathlib.Path(__file__).parent / "loose.txt")
    .read_text(encoding="utf-8")
    .splitlines()
)
print(f"THE SAME RUNS: {sum(w in lines for w in want)} of {len(want)} lines as before")
if len(want) != 5 or any(w not in lines for w in want):
    bad.append("not the same runs")
if "pairs missed 0" not in lines:
    bad.append("pairs missed")
same = [line for line in lines if line.startswith("SAME case ")]
print("\n".join(same))
if len(same) != 10 or any(" true " not in line for line in same):
    bad.append("other bits with the parts than without")

# what the file has, and the parts told of
RAW = next(line for line in lines if line.startswith("TERMS ")).split()[1:]
GROUPS = {
    "tap": [], "pull to the middle": ["pull"], "friction and soft brake": ["drag", "soft"], "cap": ["cut"], "weight": ["weight"],
    "pressure": ["pairs1", "pairs2", "pairs3", "pairs4"], "floor": ["floor1", "floor2", "floor3", "floor4", "stop"],
    "viscosity": ["viscosity"], "cohesion": ["cohesion"],
}  # fmt: skip
assert sorted(RAW) == sorted(t for g in GROUPS.values() for t in g) and len(RAW) == 16
PARTS = ["what it came with", *GROUPS]
SIZE = 3 * N * (5 + len(RAW)) + N + 2


def middle(v):
    return [math.fsum(p[c] for p in v) / N for c in range(3)]


def less(v):
    """each less the mean of all"""
    m = middle(v)
    return [[p[c] - m[c] for c in range(3)] for p in v]


def dot(a, b):
    return math.fsum(p * q for p, q in zip(a, b))


def largest(x):
    left, best = set(range(N)), []
    while left:
        todo, piece = [left.pop()], []
        while todo:
            a = todo.pop()
            piece.append(a)
            near = [
                b
                for b in left
                if sum((x[a][c] - x[b][c]) ** 2 for c in range(3)) < KERNEL * KERNEL
            ]
            left.difference_update(near)
            todo += near
        best = max(best, piece, key=len)
    return set(best)


def read(case, role, steps):
    raw = (here / "apart" / f"case{case}-{role}.f64").read_bytes()
    if len(raw) != 8 * SIZE * steps:
        bad.append(f"case {case} {role}: {len(raw)} bytes for {steps} steps")
        return []
    out = []
    for n in range(steps):
        d = struct.unpack_from(f"<{SIZE}d", raw, 8 * SIZE * n)
        a = [
            [d[o + 3 * i : o + 3 * i + 3] for i in range(N)]
            for o in range(0, 3 * N * (5 + len(RAW)), 3 * N)
        ]
        terms = dict(zip(RAW, a[3:-2]))
        part = {"tap": [[q - p for p, q in zip(b, t)] for b, t in zip(a[1], a[2])]}
        for name, of in list(GROUPS.items())[1:]:
            part[name] = [
                [math.fsum(terms[t][i][c] for t in of) for c in range(3)]
                for i in range(N)
            ]
        out.append(
            {
                "x": a[0],
                "v": a[1],
                "to": a[-2],
                "w": a[-1],
                "density": d[-N - 2 : -2],
                "most": d[-2:],
                "own": {k: less(p) for k, p in part.items()},
                "size": sum(max(abs(c) for p in of for c in p) for of in part.values()),
            }
        )
    for a, b in itertools.pairwise(out):
        if a["to"] != b["x"] or a["w"] != b["v"]:
            bad.append(
                f"case {case} {role}: a step does not begin where the last one ended"
            )
    return out


compared, worst, unseen = 0, 0.0, 0


def adds_up(what, run):
    """speed against the middle at letting go and all parts since, against the speed after every step"""
    global compared, worst, unseen
    sums = less(run[0]["v"])
    x = v = p = 0.0
    for n, s in enumerate(run, 1):
        x, v, p = max(x, s["most"][0]), max(v, s["most"][1]), p + s["size"]
        allowed = 2.02 * 2.0**-53 * (n * (540 * x + 12 * v) + (13 * n + 250) * p)
        sums = [
            [a[c] + math.fsum(of[i][c] for of in s["own"].values()) for c in range(3)]
            for i, a in enumerate(sums)
        ]
        end = less(s["w"])
        off = [abs(a - b) for q, r in zip(sums, end) for a, b in zip(q, r)]
        compared += len(off)
        worst = max(worst, *(o / allowed for o in off))
        if not all(o <= allowed for o in off):
            bad.append(
                f"{what}: after step {n - 1} the parts miss the speed, largest {max(off)} allowed {allowed}"
            )
    # the comparison must see any part that is left out
    for name in GROUPS:
        gone = [
            [math.fsum(s["own"][name][i][c] for s in run) for c in range(3)]
            for i in range(N)
        ]
        size = max(abs(c) for q in gone for c in q)
        if size > 1e-9:
            seen = any(
                not abs(sums[i][c] - gone[i][c] - end[i][c]) <= allowed
                for i in range(N)
                for c in range(3)
            )
            unseen += not seen
    print(f"ADDS UP {what}: {len(run)} steps, allowed {allowed:.1e} m/s at the end")


def table(what, run, of, first=0):
    """of: number, direction, last step; the parts along the direction from step `first` on, summed over the particles"""
    came = less(run[first]["v"])
    out = {"what it came with": [dot(came[i], n) for i, n, _ in of]}
    for name in GROUPS:
        out[name] = [
            math.fsum(dot(s["own"][name][i], n) for s in run[first : last + 1])
            for i, n, last in of
        ]
    total = {k: math.fsum(v) for k, v in out.items()}
    outward = math.fsum(t for t in total.values() if t > 0)
    print(
        f"{what}: outward parts together {outward:.4f} m/s, all parts {math.fsum(total.values()):.4f} m/s"
    )
    for k in PARTS:
        print(
            f"    {k:<24} {total[k]:+9.4f} m/s  {total[k] / outward if outward > 0 else math.nan:+7.3f} of the outward ones; by particle "
            + " ".join(f"{i}: {t:+.4f}" for (i, _, _), t in zip(of, out[k]))
        )
    return total, outward


cases = {
    (m[1], m[2]): m
    for line in lines
    if (
        m := re.match(
            r"RUN case (\d) (\w+): start (\d+), (\w+), .* clock (\d), at most (\d+) away; parts of steps 0 to (\d+); particles a cut of each particle would change (\d+), a cut of the middle (\d+); at rest (\w+)(?:\((\d+)\))? steps after the last tap; (\d+) steps in all; taps before steps \[(.*)\]$",
            line,
        )
    )
}
if sorted(cases) != sorted(
    (str(c), role) for c in range(1, 6) for role in ("fails", "stays")
):
    bad.append(f"runs {sorted(cases)}")
gone = {}
for line in lines:
    if m := re.match(r"AWAY case (\d) (\w+) after step (\d+): \[(.*)\]$", line):
        gone.setdefault((m[1], m[2]), {})[int(m[3])] = [
            int(n) for n in m[4].split(", ")
        ]
if any(role != "fails" for _, role in gone) or len(gone) != 5:
    bad.append("away: not the five")
cause = []
for case in sorted({c for c, _ in cases}):
    m = cases[case, "fails"]
    steps, taps, away = (
        int(m[7]) + 1,
        [int(t) for t in m[13].split(", ")],
        gone[case, "fails"],
    )
    peak, of = steps - 1, away[steps - 1]
    first = next(n for n in range(peak, -1, -1) if n in away and n - 1 not in away)
    runs = {role: read(case, role, steps) for role in ("fails", "stays")}
    if not all(runs.values()):
        continue
    for role, run in runs.items():
        adds_up(f"case {case} {role}", run)
    fails, stays = runs["fails"], runs["stays"]
    # the direction of each: from the nearest of the largest piece to it, after the first step at which it is away
    body, named = {}, []
    for n in range(steps):
        body[n] = largest(fails[n]["to"])
        if sorted(set(range(N)) - body[n]) != away.get(n, []):
            bad.append(f"case {case}: step {n}: others away than the program says")
    for i in of:
        last = min(n for n in away if i in away[n])
        x = fails[last]["to"]
        j = min(body[last], key=lambda j: math.dist(x[i], x[j]))
        r = math.dist(x[i], x[j])
        named.append((i, [(a - b) / r for a, b in zip(x[i], x[j])], last))
        print(
            f"case {case}: particle {i} away first after step {last}, {r:.4f} m from the nearest, {j}, direction "
            + " ".join(f"{c:+.3f}" for c in named[-1][1])
        )
    others = sorted(
        {i for n, a in away.items() if first <= n <= peak for i in a} - set(of)
    )
    print(
        f"case {case}: away first after step {first}, most after step {peak}: {of}; away in between and not then: {others}"
    )
    failing = table(f"CASE {case}, THE START THAT FAILS", fails, named)
    # the same places in the start that stays whole, at the tap that set the first off
    tap = max(t for t in taps if t <= first)

    def place(x):
        c = middle(x)
        return [
            (
                math.hypot(p[0] - c[0], p[2] - c[2]),
                p[1] - c[1],
                [p[0] - c[0], p[2] - c[2]],
            )
            for p in x
        ]

    a, b = place(fails[tap]["x"]), place(stays[tap]["x"])
    pairs = sorted(
        (math.hypot(a[i][0] - b[j][0], a[i][1] - b[j][1]), i, j)
        for i in of
        for j in range(N)
    )
    like = {}
    for r, i, j in pairs:
        if i not in like and j not in [o for o, _ in like.values()]:
            like[i] = (j, r)
    there = []
    for i, n, last in named:
        j, r = like[i]
        # outward from the axis, around it and up: the same three shares there
        (e, _, p), (f, _, q) = a[i], b[j]
        out, round_ = (n[0] * p[0] + n[2] * p[1]) / e, (n[2] * p[0] - n[0] * p[1]) / e
        there.append(
            (
                j,
                [
                    (out * q[0] - round_ * q[1]) / f,
                    n[1],
                    (out * q[1] + round_ * q[0]) / f,
                ],
                last,
            )
        )
        print(
            f"case {case}: before tap at step {tap} particle {i} is {a[i][0]:.4f} m from the axis and {a[i][1]:+.4f} m over the middle, {j} of the whole one {b[j][0]:.4f} and {b[j][1]:+.4f}; direction outward {out:+.3f} around {round_:+.3f} up {n[1]:+.3f}"
        )
    whole = table(
        f"CASE {case}, THE START THAT STAYS WHOLE, the same places", stays, there
    )
    for name, of_run in (("fails", fails), ("stays", stays)):
        lowest = sorted(range(N), key=lambda i: of_run[tap]["x"][i][1])[:6]
        print(
            f"case {case} {name}: the six lowest before that tap "
            + ", ".join(f"{i} at {of_run[tap]['x'][i][1]:.4f} m" for i in lowest)
        )
    table(
        f"BESIDE, CASE {case}, from the tap at step {tap} on, the start that fails",
        fails,
        named,
        tap,
    )
    table(
        f"BESIDE, CASE {case}, from the tap at step {tap} on, the start that stays whole",
        stays,
        there,
        tap,
    )
    cause.append(
        {k: (failing[0][k] / failing[1], failing[0][k], whole[0][k]) for k in PARTS}
    )
    # the drawn body from letting go to the end, and with half of it moved away
    f32 = here / "apart" / f"case{case}-fails.f32"
    seen = {}
    for how in ("as it is", "plant"):
        seen[how] = [
            line.split()
            for line in subprocess.run(
                [pieces, str(f32), *([how] if how == "plant" else [])],
                capture_output=True,
                text=True,
                check=True,
            ).stdout.splitlines()
        ]
        if len(seen[how]) != int(m[12]) + 1:
            bad.append(f"case {case}: the drawn body in {len(seen[how])} places")
    if any(int(s[2]) < 2 for s in seen["plant"]):
        bad.append(f"case {case}: the second piece is not seen")
    if [
        int(s[0]) - 1 for s in seen["as it is"] if s[1] != "0" and 1 <= int(s[0]) <= 660
    ] != sorted(away):
        bad.append(f"case {case}: the drawn body's places have others away")
    fine = [s for s in seen["as it is"] if s[5] != "-"]
    torn = [s for s in seen["as it is"] if s[2] != "1" or s[5] not in ("-", "1")]
    print(
        f"DRAWN case {case}: {len(seen['as it is'])} states from letting go to the end, not one piece in {len(torn)}; {len(fine)} of them read at 0.5 cm too; states with a particle away {len(away)}, of these read at 0.5 cm {sum(s[1] != '0' for s in fine)}; with half of the body moved off two or more pieces in {sum(int(s[2]) > 1 for s in seen['plant'])}"
    )
    print("\n".join(f"  state {s[0]}: {' '.join(s[1:])}" for s in torn))
print(
    f"SUMS compared {compared}, the worst uses {worst:.3f} of its bound; parts left out that the sum did not see: {unseen}"
)
if not compared or unseen:
    bad.append("the sums: nothing compared, or a part left out is not seen")
print(
    "SHARE OF THE OUTWARD PARTS, five starts (in brackets m/s there and in the start that stays whole)"
)
for k in PARTS:
    print(
        f"  {k:<24} "
        + "  ".join(f"{c[k][0]:+.3f} ({c[k][1]:+.3f}, {c[k][2]:+.3f})" for c in cause)
        + f"  at least half in {sum(c[k][0] >= 0.5 for c in cause)} of {len(cause)}"
    )

# the two recordings
for role, seed, name in (
    ("fails", 8, "pull85-tapped-008"),
    ("stays", 9, "pull85-tapped-009"),
):
    m = cases["2", role]
    raw = (here / "apart" / f"{name}.f32").read_bytes()
    taps, frames = [int(t) for t in m[13].split(", ")], len(raw) // (12 * N)
    away = gone.get(("2", role), {})
    at = [struct.unpack_from(f"<{3 * N}f", raw, 12 * N * n) for n in range(frames)]
    # a particle goes at most the page's cap and the largest push of one step; a gap or a jump would be far more
    jump = max(abs(a - b) for p, q in itertools.pairwise(at) for a, b in zip(p, q))
    if (
        len(raw) % (12 * N)
        or frames != LEVEL + 1 + int(m[12])
        or int(m[3]) != seed
        or m[10] != "Some"
        or m[8] != "0"
        or m[9] != "0"
        or not jump < 50
    ):
        bad.append(f"{name}: {frames} frames, largest move {jump} cm, {m[0]}")
        continue
    # frame 60 is the body as it is let go; the state after step n is frame 61 + n; a tap before step n meets frame 60 + n
    rest = LEVEL + taps[-1] + int(m[11])
    frame = {LEVEL + 1 + n: of for n, of in away.items()}
    info = {
        "file": f"{name}.f32", "sha256": hashlib.sha256(raw).hexdigest(), "frames": frames, "start": seed, "pull_toward_middle_per_s2": 85,
        "hand": "lands softly (at most 1.5 m/s at the touch)", "run": int(run_id), "program": commit,
        "scene": "pulled up and down three times, let go at the fastest straight down, then 80 taps from above through the middle, clock 2",
        "speed_limit_at_letting_go": {"in_the_program": True, "form": "each particle at most 2.2 m/s on each axis", "limit_of_the_middle_in_this_run": False, "particles_changed": int(m[8]), "particles_a_limit_of_the_middle_would_change": int(m[9]), "idle_here": True},
        "let_go_frame": LEVEL, "let_go_s": round(LEVEL / 60, 4), "tap_frames": [LEVEL + t for t in taps], "tap_note": "a tap changes the speeds of the frame it is named at; its first effect on the places is one frame later",
        "at_rest_frame": rest, "at_rest_s": round(rest / 60, 4), "end_s": round((frames - 1) / 60, 4),
        "frames_with_particles_away": [{"frame": f, "s": round(f / 60, 4), "particles": of} for f, of in sorted(frame.items())],
        "most_particles_away": max(map(len, away.values()), default=0),
    }  # fmt: skip
    (here / "apart" / f"{name}.json").write_text(
        json.dumps(info, indent=1) + "\n", encoding="utf-8"
    )
    print(
        f"RECORDING {name}: {frames} frames, let go {LEVEL}, at rest {rest}, frames with a particle away {len(frame)}, largest move of a coordinate in a frame {jump:.2f} cm, sha256 {info['sha256']}"
    )

form = re.compile(
    r"MOVED (\w+), (\S+) m, (\w), start (\d+): tap (\d+) steps after letting go, (\d+) particles, .* after 1 to 12 steps \[(.*)\] m$"
)
moved = {}
for part in sorted(here.glob("moved-*.txt")):
    text = part.read_text(encoding="utf-8").splitlines()
    if "pairs missed 0" not in text:
        bad.append(f"{part.name}: pairs missed")
    for line in text:
        if m := form.match(line):
            print(line)
            moved.setdefault(m.groups()[:3], {})[int(m[4])] = [
                float(n) for n in m[7].split(", ")
            ]
if sorted(moved) != sorted(
    (b, h, t) for b in ("whole", "band") for h in ("0.43", "0.49") for t in "CD"
) or any(
    set(v) != set(range(1, 21)) or any(len(n) != 12 for n in v.values())
    for v in moved.values()
):
    bad.append("moved: a run is missing")
for key, of in sorted(moved.items()):
    print(
        f"MOVED, 20 STARTS, {', '.join(key)}: smallest / middle / largest in mm after 1 to 12 steps: "
        + ", ".join(
            f"{1000 * min(n):.1f} / {500 * (sorted(n)[9] + sorted(n)[10]):.1f} / {1000 * max(n):.1f}"
            for n in zip(*of.values())
        )
    )
print("\n".join("BAD " + b for b in bad[:60]))
sys.exit(1 if bad else 0)
