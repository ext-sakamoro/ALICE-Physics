#!/usr/bin/env python3
"""Exact reference corpus for the cloth crossings counter's vertex-face event test.

Each row is a vertex p and a triangle abc. All four points move linearly over a frame
t in [0, 1]: p(t), a(t), b(t), c(t). The triangle moves too; it is not frozen at its end
pose. The reference answer uses exact rational arithmetic (sympy):
  - the coplanarity polynomial f(t) = det[b - a, c - a, p - a] is factored over the
    rationals;
  - every real root in the frame interval (0, 1] is located with an exact isolating
    interval (the root helpers of gen_edge_pair_event_corpus.py);
  - at each root, whether p lies in the closed triangle is decided in 3D with the
    triangle normal n = (b - a) x (c - a): p is inside iff
    ((v' - v) x (p - v)) . n >= 0 for the three edges (v, v') = (a, b), (b, c), (c, a).
    Each sign is decided exactly at the root.

  event  = 1 when the sum of the multiplicities of the meeting instants in (0, 1] is odd
  fzero  = 1 when f is identically zero (coplanar motion; never an event)
  degen  = 1 when at some root in (0, 1] the triangle has zero area (n = 0): it has no
           plane there, so there is no meeting at that root and it is not counted
  boundary = a meeting instant at t = 1; maxmult = the largest multiplicity among the
           real roots in (0, 1]

The method shares nothing with the Rust implementation, which isolates roots by Bernstein
subdivision and decides the inside test with 2D orientation signs on a projection axis.

Row format (whitespace separated):
  family shift p0 p1 a0 a1 b0 b1 c0 c1 (x y z each) event fzero boundary maxmult degen
Coordinates are integers in units of 2^-shift (shift <= 64), so a Fix128 raw value is
int << (64 - shift).

Families of note:
  static     the triangle does not move. The Rust test checks these rows against the end-pose
             chord test chord_crosses_triangle as well.
  together   the vertex and the triangle move by one rigid motion: a common translation,
             or a 90 degree turn about an integer axis, which with linear interpolation
             scales by det = (1-t)^2 + t^2 > 0 and never makes them coplanar. Expected 0
             (asserted here).
  sweep      the vertex is still and the triangle sweeps over it: an end-pose chord has
             zero length and sees nothing.
  frame53    the raw input of the crumple scene, frame 53, vertex 48 vs triangle
             [49, 58, 57]. The end-pose chord counts it; the motion has no coplanar instant
             in (0, 1].

Usage: gen_vertex_face_event_corpus.py OUT [--seed N]
       gen_vertex_face_event_corpus.py --chord-grid  (the V and E terms of one cloth test scene)
"""

import random
import sys
from fractions import Fraction

import sympy as sp

from gen_edge_pair_event_corpus import (
    cross,
    dot,
    frame_roots,
    lin,
    scaled,
    signed_perm,
    sub,
    truth as edge_truth,
    vec,
)

MIN_ROWS = 2000
MIN_KIND = {
    "event": 300,
    "fzero": 60,
    "degen": 40,
    "boundary": 40,
    "mult2": 40,
    "mult3": 40,
    "start": 40,
    "on_edge": 40,
    "on_corner": 30,
    "static": 300,
    "static_event": 80,
    "together": 100,
    "sweep_event": 80,
}

# crumple (thickness 1/100, bump 3), frame 53: vertex 48, then triangle 49, 58, 57;
# start and end pose of each, raw Fix128 values (shift 64)
FRAME53 = [
    [93003623059602385862, -39527446018687766000, 87511821936111219314],
    [75525389862653423130, -46364485062235553277, 79525139547866410076],
    [108946861331946537576, -40602111587031804292, 91788361795334578523],
    [95158170265226607491, -46312441340629854823, 82441718080404269183],
    [93248488521296624008, -31670928833438021835, 107168778608762371259],
    [93248488521296624008, -31670928833438021835, 107168778608762371259],
    [84852990668872804347, -23887159534271226808, 93087294476168887526],
    [84852990668872804347, -23887159534271226808, 93087294476168887526],
]


def truth(pts):
    p, a, b, c = (lin(pts[2 * k], pts[2 * k + 1]) for k in range(4))
    ba, ca, pa = sub(b, a), sub(c, a), sub(p, a)
    n = cross(ba, ca)
    f = dot(n, pa)
    if f.is_zero:
        return dict(event=0, fzero=1, boundary=0, maxmult=0, degen=0)
    total, boundary, maxmult, degen = 0, 0, 0, 0
    for root, m in frame_roots(f):
        maxmult = max(maxmult, m)
        s = root.sign
        if all(s(x) == 0 for x in n):
            degen = 1
            continue
        inside = all(
            s(dot(cross(sub(w, v), sub(p, v)), n)) >= 0 for v, w in ((a, b), (b, c), (c, a))
        )
        if inside:
            total += m
            boundary |= int(root.rational == 1)
    return dict(event=total % 2, fzero=0, boundary=boundary, maxmult=maxmult, degen=degen)


# ---- families -------------------------------------------------------------------------


def generic(rng):
    return 0, [vec(rng, 4) for _ in range(8)]


def triangle(rng):
    while True:
        a, e, w = vec(rng, 3), vec(rng, 3), vec(rng, 3)
        if cross(e, w) != [0, 0, 0]:
            return a, e, w


def moving(points, ts, rng, still=()):
    """Endpoints of points that sit at the given positions at t = ts, each with a random
    velocity (zero for the indices in still)."""
    out = []
    for k, x in enumerate(points):
        v = [0, 0, 0] if k in still else vec(rng, 4)
        out += [[x[i] - ts * v[i] for i in range(3)], [x[i] + (1 - ts) * v[i] for i in range(3)]]
    return out


def through(rng, t_num, where="inside", still=()):
    """p meets the triangle at t* = t_num/8 at barycentric (u, v) on a 1/4 grid."""
    a, e, w = triangle(rng)
    if where == "inside":
        u, v = Fraction(rng.randint(1, 2), 4), Fraction(1, 4)
    elif where == "edge":
        u, v = rng.choice(
            [(Fraction(k, 4), Fraction(0)) for k in (1, 2, 3)]
            + [(Fraction(0), Fraction(k, 4)) for k in (1, 2, 3)]
            + [(Fraction(k, 4), Fraction(4 - k, 4)) for k in (1, 2, 3)]
        )
    else:  # corner
        u, v = rng.choice([(Fraction(0), Fraction(0)), (Fraction(1), Fraction(0)), (Fraction(0), Fraction(1))])
    A = [Fraction(x) for x in a]
    B = [A[i] + e[i] for i in range(3)]
    C = [A[i] + w[i] for i in range(3)]
    P = [A[i] + u * e[i] + v * w[i] for i in range(3)]
    return scaled(moving([P, A, B, C], Fraction(t_num, 8), rng, still))


def static(rng):
    """The triangle does not move; p's chord ends on either side, on the plane, or misses."""
    a, b, c = triangle_points(rng)
    kind = rng.randrange(4)
    if kind == 0:
        return 0, [vec(rng, 4), vec(rng, 4), a, a, b, b, c, c]
    shift, pts = through(rng, rng.choice((0, 4, 8, 3, 5)), rng.choice(("inside", "edge", "corner")), still=(1, 2, 3))
    return shift, pts


def triangle_points(rng):
    a, e, w = triangle(rng)
    return a, [a[i] + e[i] for i in range(3)], [a[i] + w[i] for i in range(3)]


def together(rng):
    p, (a, b, c) = vec(rng, 4), triangle_points(rng)
    if rng.random() < 0.5:
        v = vec(rng, 4)
        return 0, [q for x in (p, a, b, c) for q in (x, [x[i] + v[i] for i in range(3)])]
    # a 90 degree turn about an axis through an integer centre, axis along x, y or z
    ax, o = rng.randrange(3), vec(rng, 3)
    i, j = [k for k in range(3) if k != ax]

    def turn(x):
        r = list(x)
        r[i] = o[i] - (x[j] - o[j])
        r[j] = o[j] + (x[i] - o[i])
        return r

    return 0, [q for x in (p, a, b, c) for q in (x, turn(x))]


def from_rows(rng, rows):
    """rows(q, p) -> 4 functions of t (p, a, b, c); signed permutation and translation."""
    q = rng.choice((2, 4, 8))
    p = rng.randint(1, q - 1)
    fns = rows(q, p)
    tr, off = signed_perm(rng), vec(rng, 3)
    pts = []
    for fn in fns:
        for t in (Fraction(0), Fraction(1)):
            x = tr(fn(t))
            pts.append([x[k] + off[k] for k in range(3)])
    return scaled(pts)


def graze(rng):
    # plane through a, b and c(t) = (0, 4, 8u); p = (0, u - 2, 2u): f = -8 u^2 * const,
    # p = (0, -2, 0) inside the triangle at u = 0
    def rows(q, p):
        u = lambda t: q * t - p
        return (
            lambda t: [Fraction(0), u(t) - 2, 2 * u(t)],
            lambda t: [Fraction(-4), Fraction(-4), Fraction(0)],
            lambda t: [Fraction(4), Fraction(-4), Fraction(0)],
            lambda t: [Fraction(0), Fraction(4), 8 * u(t)],
        )

    return from_rows(rng, rows)


def triple(rng):
    # [b - a, c - a, p - a] upper triangular with u on the diagonal: f = u^3, p = a at u = 0
    def rows(q, p):
        u = lambda t: q * t - p
        return (
            lambda t: [Fraction(0), Fraction(0), u(t)],
            lambda t: [Fraction(0), Fraction(0), Fraction(0)],
            lambda t: [u(t), Fraction(1), Fraction(0)],
            lambda t: [Fraction(0), u(t), Fraction(1)],
        )

    return from_rows(rng, rows)


def degenerate(rng):
    """c passes through the line ab at t* while p is anywhere: n(t*) = 0, so f(t*) = 0."""
    a, e = vec(rng, 3), vec(rng, 3)
    if e == [0, 0, 0]:
        e = [1, 0, 0]
    A = [Fraction(x) for x in a]
    B = [A[i] + e[i] for i in range(3)]
    k = Fraction(rng.randint(-4, 8), 4)
    C = [A[i] + k * e[i] for i in range(3)]
    P = [Fraction(x) for x in vec(rng, 3)]
    return scaled(moving([P, A, B, C], Fraction(rng.randint(1, 8), 8), rng))


def coplanar(rng):
    pts = []
    for _ in range(4):
        p0, p1 = vec(rng, 4), vec(rng, 4)
        p0[2] = p1[2] = 0
        pts += [p0, p1]
    return 0, pts


def collapse(rng):
    m = vec(rng, 3)
    return 0, [q for _ in range(4) for q in (vec(rng, 4), list(m))]


def extreme(rng):
    shift, pts = through(rng, rng.randint(1, 8), rng.choice(("inside", "edge")))
    if rng.random() < 0.5:
        big = max(abs(x) for p in pts for x in p) or 1
        k = 62 + shift - big.bit_length()
        return shift, [[x << k for x in p] for p in pts]
    return 64, pts


def disjoint_hull(rng):
    """The triangle's start and end boxes are disjoint and the meeting is between them:
    a flat triangle moving along its normal axis from +h to -h past a still vertex."""
    ax = rng.randrange(3)
    h = rng.randint(1, 4)
    i, j = [k for k in range(3) if k != ax]
    tri = [[0, 0], [4, 0], [0, 4]]
    pts = []
    p = [0, 0, 0]
    p[i], p[j] = 1, 1
    pts += [list(p), list(p)]
    for x, y in tri:
        s, e = [0, 0, 0], [0, 0, 0]
        s[i], s[j], s[ax] = x, y, h
        e[i], e[j], e[ax] = x, y, -h
        pts += [s, e]
    return 0, pts


FAMILIES = [
    ("generic", 700, generic),
    ("through", 400, lambda r: through(r, r.randint(1, 7))),
    ("on_edge", 100, lambda r: through(r, r.randint(1, 7), "edge")),
    ("on_corner", 80, lambda r: through(r, r.randint(1, 7), "corner")),
    ("boundary1", 80, lambda r: through(r, 8)),
    ("start0", 80, lambda r: through(r, 0)),
    ("static", 400, static),
    ("together", 120, together),
    ("sweep", 120, lambda r: through(r, r.randint(1, 8), r.choice(("inside", "edge")), still=(0,))),
    ("graze", 80, graze),
    ("triple", 80, triple),
    ("degenerate", 80, degenerate),
    ("coplanar", 80, coplanar),
    ("collapse", 30, collapse),
    ("extreme", 100, extreme),
    ("disjoint_hull", 20, disjoint_hull),
]


def grid_scene():
    """The two-sheet scene of the cloth test
    `the_chord_grid_gives_the_repair_of_the_full_scan_and_every_pierce_is_a_zone_pair`,
    built from its description: sheet 0 still at y = 0, sheet 1 (rows reversed) at
    y = 8/16 moving by (d, -1, -d), d = (i % 5 - 2)/64."""
    res = 7
    start, tris = [], []
    for sheet, y, dx, dz in [(0, 0, 0, 0), (1, 8, 5, 6)]:
        o = sheet * res * res
        for r in range(res):
            for k in range(res):
                row = r if sheet == 0 else res - 1 - r
                start.append((Fraction(16 * k + dx, 16), Fraction(y, 16), Fraction(16 * row + dz, 16)))
        for r in range(res - 1):
            for k in range(res - 1):
                v = o + r * res + k
                tris.append((v, v + 1, v + res))
                tris.append((v + 1, v + res + 1, v + res))
    end = list(start)
    for i in range(res * res, 2 * res * res):
        d = Fraction(i % 5 - 2, 64)
        x, y, z = start[i]
        end[i] = (x + d, y - 1, z - d)
    return res, start, end, tris


def chord_grid_terms():
    """V and E over ALL non-incident pairs of the scene, decided by the two truth()s (no
    broad phase: every vertex x every triangle not containing it, every edge pair with no
    shared vertex)."""
    res, start, end, tris = grid_scene()
    q = lambda i: [sp.Rational(x.numerator, x.denominator) for x in start[i]]
    r = lambda i: [sp.Rational(x.numerator, x.denominator) for x in end[i]]
    sheet = lambda i: i // (res * res)
    v_by = {(0, 0): 0, (0, 1): 0, (1, 0): 0, (1, 1): 0}
    vpairs = 0
    for v in range(len(start)):
        for t in tris:
            if v in t:
                continue
            vpairs += 1
            pts = [q(v), r(v)] + [x for k in t for x in (q(k), r(k))]
            v_by[(sheet(v), sheet(t[0]))] += truth(pts)["event"]
    edges = sorted({tuple(sorted((t[a], t[b]))) for t in tris for a, b in ((0, 1), (1, 2), (2, 0))})
    e_by = {(0, 0): 0, (0, 1): 0, (1, 1): 0}
    epairs = 0
    for i, e in enumerate(edges):
        for f in edges[i + 1 :]:
            if set(e) & set(f):
                continue
            epairs += 1
            pts = [q(e[0]), r(e[0]), q(e[1]), r(e[1]), q(f[0]), r(f[0]), q(f[1]), r(f[1])]
            key = tuple(sorted((sheet(e[0]), sheet(f[0]))))
            e_by[key] += edge_truth(pts)["event"]
    V, E = sum(v_by.values()), sum(e_by.values())
    print(
        f"chord grid: {vpairs} vertex-triangle pairs, V by (vertex sheet, triangle sheet) {v_by}; "
        f"{epairs} edge pairs, E by sheets {e_by}; V = {V}, E = {E}, V + E = {V + E}"
    )


def main():
    args = sys.argv[1:]
    if args == ["--chord-grid"]:
        chord_grid_terms()
        return
    if not args:
        sys.exit(__doc__)
    out, seed = args[0], 20261214
    if "--seed" in args:
        seed = int(args[args.index("--seed") + 1])
    rng = random.Random(seed)
    rows, kinds = [], dict.fromkeys(MIN_KIND, 0)
    named = [("frame53", 64, FRAME53)]
    gen = [(name, count, g) for name, count, g in FAMILIES]
    todo = [(n, lambda r, s=s, p=p: (s, p)) for n, s, p in named] + [
        (name, g) for name, count, g in gen for _ in range(count)
    ]
    for name, g in todo:
        shift, pts = g(rng)
        assert 0 <= shift <= 64
        for p in pts:
            for x in p:
                raw = x << (64 - shift)
                assert -(1 << 127) <= raw < (1 << 127), (name, x, shift)
        res = truth([[sp.Rational(x) for x in p] for p in pts])
        if name == "frame53":
            assert res["event"] == 0 and res["maxmult"] == 0, res
        if name == "together":
            assert res["event"] == 0, (pts, res)
        if name == "disjoint_hull":
            assert res["event"] == 1, (pts, res)
        kinds["event"] += res["event"]
        kinds["fzero"] += res["fzero"]
        kinds["degen"] += res["degen"]
        kinds["boundary"] += res["boundary"]
        kinds["mult2"] += int(res["maxmult"] == 2)
        kinds["mult3"] += int(res["maxmult"] >= 3)
        kinds["start"] += int(name == "start0")
        kinds["on_edge"] += int(name == "on_edge" and res["event"] == 1)
        kinds["on_corner"] += int(name == "on_corner" and res["event"] == 1)
        kinds["static"] += int(name == "static")
        kinds["static_event"] += int(name == "static" and res["event"] == 1)
        kinds["together"] += int(name == "together")
        kinds["sweep_event"] += int(name == "sweep" and res["event"] == 1)
        flat = " ".join(str(x) for p in pts for x in p)
        rows.append(
            f"{name} {shift} {flat} {res['event']} {res['fzero']} {res['boundary']} "
            f"{res['maxmult']} {res['degen']}"
        )
    print(f"rows {len(rows)} kinds {kinds}", file=sys.stderr)
    assert len(rows) >= MIN_ROWS, len(rows)
    short = {k: v for k, v in kinds.items() if v < MIN_KIND[k]}
    assert not short, f"corpus misses cases: {short}"
    with open(out, "w") as fh:
        fh.write(
            "# vertex-face event reference corpus (scripts/gen_vertex_face_event_corpus.py, "
            f"seed {seed})\n"
            "# family shift p0 p1 a0 a1 b0 b1 c0 c1 (x y z each) event fzero boundary maxmult degen\n"
        )
        fh.write("\n".join(rows) + "\n")


if __name__ == "__main__":
    main()
