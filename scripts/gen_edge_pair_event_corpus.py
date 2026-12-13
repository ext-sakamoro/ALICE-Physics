#!/usr/bin/env python3
"""Exact reference corpus for the cloth crossings counter's edge-pair event test.

Each row is two edges whose four endpoints move linearly over a frame t in [0, 1]:
a(t), b(t) (edge 1) and c(t), d(t) (edge 2). The reference answer is computed with
exact rational arithmetic (sympy): the coplanarity polynomial
f(t) = det[b - a, c - a, d - a] is factored over the rationals, every real root in the
frame interval (0, 1] is located with exact isolating intervals, and whether the two
segments meet at that instant is decided by signs of polynomials at the root, each
decided exactly (a polynomial that is not divisible by the root's irreducible factor is
evaluated at a rational point of an interval refined until the polynomial has no root in
it).

  event  = 1 when the sum of the multiplicities of the meeting instants in (0, 1] is odd
  fzero  = 1 when f is identically zero (coplanar motion; never an event)
  degen  = 1 when at some root in (0, 1] an edge has zero length: such an edge is not a
           segment and has no meeting at that root (it is not counted)

The method shares nothing with the Rust implementation (which isolates roots by Bernstein
subdivision and decides the in-segment conditions on a projection axis): here the
segments' meeting is decided in 3D with the edge-pair normal n = (b - a) x (d - c), and the
collinear case (n = 0) by projection onto the edge.

Row format (whitespace separated):
  family shift a0x a0y a0z a1x a1y a1z b0x ... d1z event fzero nzero boundary maxmult degen
coordinates are integers in units of 2^-shift (shift <= 64), so a Fix128 raw value is
int << (64 - shift). `nzero` = a meeting instant at which n = 0, `boundary` = a meeting
instant at t = 1, `maxmult` = the largest multiplicity among the real roots in (0, 1].

Usage: gen_edge_pair_event_corpus.py OUT [--seed N]
       gen_edge_pair_event_corpus.py --chord-grid   (the edge events of one cloth test scene)
"""

import random
import sys
from fractions import Fraction

import sympy as sp

T = sp.Symbol("t")
MIN_ROWS = 2000
# minimum rows per property, so the corpus covers every case the ruling names
MIN_KIND = {
    "event": 300,
    "fzero": 80,
    "nzero": 20,
    "boundary": 40,
    "mult2": 40,
    "mult3": 40,
    "start": 40,
    "vertex_on_edge": 40,
    "degen": 60,
}


def lin(p0, p1):
    return [sp.Poly(p0[i] + (p1[i] - p0[i]) * T, T, domain="QQ") for i in range(3)]


def sub(u, v):
    return [u[i] - v[i] for i in range(3)]


def cross(u, v):
    return [
        u[1] * v[2] - u[2] * v[1],
        u[2] * v[0] - u[0] * v[2],
        u[0] * v[1] - u[1] * v[0],
    ]


def dot(u, v):
    return u[0] * v[0] + u[1] * v[1] + u[2] * v[2]


def sgn(v):
    """Sign of an exact sympy number as an int."""
    if v > 0:
        return 1
    if v < 0:
        return -1
    return 0


class Root:
    """A real root of an irreducible factor g, with an exact isolating interval."""

    def __init__(self, g, lo, hi, rational=None):
        self.g, self.lo, self.hi, self.rational = g, lo, hi, rational

    def refine(self):
        mid = (self.lo + self.hi) / 2
        if self.g.eval(mid) == 0:  # cannot happen for an irreducible g of degree >= 2
            raise AssertionError("rational root of an irreducible factor")
        if self.g.count_roots(self.lo, mid) > 0:
            self.hi = mid
        else:
            self.lo = mid

    def sign(self, h):
        if h.is_zero:
            return 0
        if self.rational is not None:
            v = h.eval(self.rational)
            return sgn(v)
        r = h.rem(self.g)
        if r.is_zero:
            return 0
        while r.count_roots(self.lo, self.hi) > 0:
            self.refine()
        v = r.eval((self.lo + self.hi) / 2)
        assert v != 0
        return sgn(v)


def frame_roots(f):
    """(Root, multiplicity) for every real root of f in (0, 1]."""
    out = []
    _, factors = sp.factor_list(f.as_expr(), T)
    for g_expr, m in factors:
        g = sp.Poly(g_expr, T, domain="QQ")
        if g.degree() < 1:
            continue
        if g.degree() == 1:
            c1, c0 = g.all_coeffs()
            r = sp.Rational(-c0, c1)
            if 0 < r <= 1:
                out.append((Root(g, r, r, rational=r), m))
            continue
        for (lo, hi), _ in g.intervals():
            root = Root(g, sp.Rational(lo), sp.Rational(hi))
            # irrational: never exactly 0 or 1; refine until the interval is clear of both
            while (root.lo <= 0 <= root.hi) or (root.lo <= 1 <= root.hi):
                root.refine()
            if 0 < root.lo and root.hi < 1:
                out.append((root, m))
    return out


def meet(root, a, b, c, d):
    """Whether segments ab and cd share a point at the root (coplanar there)."""
    e, w = sub(b, a), sub(d, c)
    n = cross(e, w)
    s = root.sign
    if any(s(x) != 0 for x in n):
        sc = s(dot(cross(e, sub(c, a)), n))
        sd = s(dot(cross(e, sub(d, a)), n))
        sa = s(dot(cross(w, sub(a, c)), n))
        sb = s(dot(cross(w, sub(b, c)), n))
        return sc * sd <= 0 and sa * sb <= 0, False, False
    # parallel or degenerate at the root
    e_zero = all(s(x) == 0 for x in e)
    w_zero = all(s(x) == 0 for x in w)
    if e_zero or w_zero:
        # a zero-length edge is not a segment: no edge meeting (reported as degen)
        return False, True, True
    if any(s(x) != 0 for x in cross(e, sub(c, a))):
        return False, True, False  # parallel, not collinear
    pc, pd, ln = dot(sub(c, a), e), dot(sub(d, a), e), dot(e, e)
    lo_cd = pc if s(pc - pd) <= 0 else pd
    hi_cd = pd if s(pc - pd) <= 0 else pc
    # overlap of [lo_cd, hi_cd] and [0, ln]
    return s(hi_cd) >= 0 and s(lo_cd - ln) <= 0, True, False


def truth(pts):
    a, b, c, d = (lin(pts[2 * k], pts[2 * k + 1]) for k in range(4))
    ba, ca, da = sub(b, a), sub(c, a), sub(d, a)
    f = dot(ba, cross(ca, da))
    if f.is_zero:
        return dict(event=0, fzero=1, nzero=0, boundary=0, maxmult=0, degen=0)
    total, nzero, boundary, maxmult, degen = 0, 0, 0, 0, 0
    for root, m in frame_roots(f):
        maxmult = max(maxmult, m)
        met, nz, dg = meet(root, a, b, c, d)
        degen |= int(dg)
        if met:
            total += m
            nzero |= int(nz)
            boundary |= int(root.rational == 1)
    return dict(
        event=total % 2, fzero=0, nzero=nzero, boundary=boundary, maxmult=maxmult, degen=degen
    )


# ---- families -------------------------------------------------------------------------


def rint(rng, k):
    return rng.randint(-k, k)


def vec(rng, k):
    return [rint(rng, k) for _ in range(3)]


def generic(rng):
    return 0, [vec(rng, 4) for _ in range(8)]


def through(rng, t_num, den=8, vertex=False):
    """Edges that meet at t* = t_num/den: meeting point M, at edge parameters on a 1/4
    grid (0 and 1 give a vertex on the other edge), then random velocities."""
    m, e, w = vec(rng, 3), vec(rng, 3), vec(rng, 3)
    if e == [0, 0, 0]:
        e = [1, 0, 0]
    if w == [0, 0, 0]:
        w = [0, 1, 0]
    sg, mu = Fraction(rng.randint(0, 4), 4), Fraction(rng.randint(0, 4), 4)
    if vertex:
        # a vertex of edge 1 lies exactly on edge 2 at the instant (closed in-segment rule)
        sg, mu = Fraction(rng.choice((0, 1))), Fraction(rng.randint(1, 3), 4)
    at = [Fraction(m[i]) - sg * e[i] for i in range(3)]
    bt = [at[i] + e[i] for i in range(3)]
    ct = [Fraction(m[i]) - mu * w[i] for i in range(3)]
    dt = [ct[i] + w[i] for i in range(3)]
    ts = Fraction(t_num, den)
    pts = []
    for p in (at, bt, ct, dt):
        v = vec(rng, 4)
        p0 = [p[i] - ts * v[i] for i in range(3)]
        p1 = [p[i] + (1 - ts) * v[i] for i in range(3)]
        pts += [p0, p1]
    return scaled(pts)


def scaled(pts):
    """Fractions with denominators dividing 2^k -> (shift, integer points)."""
    shift = 0
    for p in pts:
        for x in p:
            dden = Fraction(x).denominator
            k = dden.bit_length() - 1
            assert dden == 1 << k, x
            shift = max(shift, k)
    return shift, [[int(Fraction(x) * (1 << shift)) for x in p] for p in pts]


def signed_perm(rng):
    perm = rng.sample(range(3), 3)
    sg = [rng.choice((-1, 1)) for _ in range(3)]
    return lambda p: [sg[i] * p[perm[i]] for i in range(3)]


def from_poly_construction(rng, rows_at):
    """rows_at(q, p) -> 4 functions of (t as Fraction) giving points; endpoints at t = 0, 1,
    transformed by a signed permutation and an integer translation."""
    q = rng.choice((2, 4, 8))
    p = rng.randint(1, q - 1)
    fns = rows_at(q, p)
    tr, off = signed_perm(rng), vec(rng, 3)
    pts = []
    for fn in fns:
        for t in (Fraction(0), Fraction(1)):
            x = tr(fn(t))
            pts.append([x[i] + off[i] for i in range(3)])
    return scaled(pts)


def graze(rng):
    # f = (q t - p)^2 up to a constant: a passes through the line of cd and back
    def rows(q, p):
        u = lambda t: q * t - p
        return (
            lambda t: [Fraction(0), u(t), Fraction(0)],
            lambda t: [Fraction(0), Fraction(1), u(t)],
            lambda t: [Fraction(-2), Fraction(0), Fraction(0)],
            lambda t: [Fraction(2), Fraction(0), Fraction(0)],
        )

    return from_poly_construction(rng, rows)


def triple(rng):
    # rows of [b - a, c - a, d - a] upper triangular with u = q t - p on the diagonal
    def rows(q, p):
        u = lambda t: q * t - p
        return (
            lambda t: [Fraction(0), Fraction(0), Fraction(0)],
            lambda t: [u(t), Fraction(1), Fraction(0)],
            lambda t: [Fraction(0), u(t), Fraction(1)],
            lambda t: [Fraction(0), Fraction(0), u(t)],
        )

    return from_poly_construction(rng, rows)


def turning_collinear(rng):
    # ab turns into the line of cd and lies along it at t* (n = 0 at the meeting instant)
    def rows(q, p):
        u = lambda t: q * t - p
        k = rng.choice((1, 2, 3))
        return (
            lambda t: [Fraction(0), u(t), Fraction(0)],
            lambda t: [Fraction(1), 2 * u(t), k * u(t)],
            lambda t: [Fraction(-2), Fraction(0), Fraction(0)],
            lambda t: [Fraction(2), Fraction(0), Fraction(0)],
        )

    return from_poly_construction(rng, rows)


def coplanar(rng):
    pts = []
    for _ in range(4):
        p0, p1 = vec(rng, 4), vec(rng, 4)
        p0[2] = p1[2] = 0
        pts += [p0, p1]
    return 0, pts


def extreme(rng):
    shift, pts = through(rng, rng.randint(1, 8))
    if rng.random() < 0.5:
        # large: scale toward the top of the Fix128 integer range (|coord| < 2^62)
        big = max(abs(x) for p in pts for x in p) or 1
        k = 62 + shift - big.bit_length()
        return shift, [[x << k for x in p] for p in pts]
    # tiny: the same shape in raw units (shift 64)
    return 64, pts


def collapse(rng):
    """Every endpoint goes to one point M at t = 1 (the whole cloth collapsing): f(1) = 0
    and both edges have zero length there, so there is no meeting."""
    m = vec(rng, 3)
    return 0, [p for _ in range(4) for p in (vec(rng, 4), list(m))]


def edge_collapse(rng):
    """Edge ab shrinks to a point M on segment cd at t* = j/8 (both a and b pass through M
    then): without the zero-length rule this is a meeting; with it, none at t*."""
    m, w = vec(rng, 3), vec(rng, 3)
    if w == [0, 0, 0]:
        w = [1, 0, 0]
    mu = Fraction(rng.randint(0, 4), 4)
    ct = [Fraction(m[i]) - mu * w[i] for i in range(3)]
    dt = [ct[i] + w[i] for i in range(3)]
    ts = Fraction(rng.randint(1, 8), 8)
    pts = []
    for p in (list(map(Fraction, m)), list(map(Fraction, m)), ct, dt):
        v = vec(rng, 4)
        pts += [[p[i] - ts * v[i] for i in range(3)], [p[i] + (1 - ts) * v[i] for i in range(3)]]
    return scaled(pts)


FAMILIES = [
    ("generic", 900, generic),
    ("through", 500, lambda r: through(r, r.randint(1, 7))),
    ("vertex_on_edge", 120, lambda r: through(r, r.randint(1, 7), vertex=True)),
    ("boundary1", 120, lambda r: through(r, 8)),
    ("start0", 120, lambda r: through(r, 0)),
    ("graze", 120, graze),
    ("triple", 120, triple),
    ("collinear", 80, turning_collinear),
    ("coplanar", 100, coplanar),
    ("extreme", 120, extreme),
    ("collapse", 40, collapse),
    ("edge_collapse", 80, edge_collapse),
]


def chord_grid_events():
    """Edge-pair events of the two-sheet scene of the cloth test
    `the_chord_grid_gives_the_repair_of_the_full_scan_and_every_pierce_is_a_zone_pair`,
    built here from its description (not from the Rust code's output): every pair of
    distinct triangle edges with no shared vertex, decided by `truth`. A pair whose swept
    boxes do not overlap cannot meet and is skipped (each box is the hull of the two end
    poses of its edge, exact for linear motion)."""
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
    edges = sorted({tuple(sorted((t[a], t[b]))) for t in tris for a, b in ((0, 1), (1, 2), (2, 0))})

    def box(e):
        pts = [start[e[0]], end[e[0]], start[e[1]], end[e[1]]]
        return [(min(p[k] for p in pts), max(p[k] for p in pts)) for k in range(3)]

    boxes = {e: box(e) for e in edges}
    events = pairs = 0
    for i, e in enumerate(edges):
        for f in edges[i + 1 :]:
            if set(e) & set(f):
                continue
            if any(boxes[e][k][1] < boxes[f][k][0] or boxes[f][k][1] < boxes[e][k][0] for k in range(3)):
                continue
            pairs += 1
            pts = [start[e[0]], end[e[0]], start[e[1]], end[e[1]], start[f[0]], end[f[0]], start[f[1]], end[f[1]]]
            events += truth([[sp.Rational(x.numerator, x.denominator) for x in p] for p in pts])["event"]
    print(f"chord grid: {len(edges)} edges, {pairs} pairs with overlapping swept boxes, {events} events")


def main():
    args = sys.argv[1:]
    if args == ["--chord-grid"]:
        chord_grid_events()
        return
    if not args:
        sys.exit(__doc__)
    out, seed = args[0], 20261213
    if "--seed" in args:
        seed = int(args[args.index("--seed") + 1])
    rng = random.Random(seed)
    rows, kinds = [], dict.fromkeys(MIN_KIND, 0)
    for name, count, gen in FAMILIES:
        for _ in range(count):
            shift, pts = gen(rng)
            assert 0 <= shift <= 64
            for p in pts:
                for x in p:
                    raw = x << (64 - shift)
                    assert -(1 << 127) <= raw < (1 << 127), (name, x, shift)
            res = truth([[sp.Rational(x) for x in p] for p in pts])
            kinds["event"] += res["event"]
            kinds["fzero"] += res["fzero"]
            kinds["nzero"] += res["nzero"]
            kinds["boundary"] += res["boundary"]
            kinds["mult2"] += int(res["maxmult"] == 2)
            kinds["mult3"] += int(res["maxmult"] >= 3)
            kinds["start"] += int(name == "start0")
            kinds["vertex_on_edge"] += int(name == "vertex_on_edge" and res["event"] == 1)
            kinds["degen"] += res["degen"]
            flat = " ".join(str(x) for p in pts for x in p)
            rows.append(
                f"{name} {shift} {flat} {res['event']} {res['fzero']} {res['nzero']} "
                f"{res['boundary']} {res['maxmult']} {res['degen']}"
            )
    print(f"rows {len(rows)} kinds {kinds}", file=sys.stderr)
    assert len(rows) >= MIN_ROWS, len(rows)
    short = {k: v for k, v in kinds.items() if v < MIN_KIND[k]}
    assert not short, f"corpus misses cases: {short}"
    with open(out, "w") as fh:
        fh.write(
            "# edge-pair event reference corpus (scripts/gen_edge_pair_event_corpus.py, "
            f"seed {seed})\n"
            "# family shift a0 a1 b0 b1 c0 c1 d0 d1 (x y z each) event fzero nzero "
            "boundary maxmult degen\n"
        )
        fh.write("\n".join(rows) + "\n")


if __name__ == "__main__":
    main()
