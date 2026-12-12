"""static_xcount.py <frames.bin> <state> [<state> ...]

Independent check of cloth self-intersection (it shares no code or predicate with src/): the
number of (mesh edge, triangle) pairs that intersect in a static state, decided exactly on
integers (an intersection-free state has zero). An edge sharing a vertex with the triangle is
skipped. Standard library only: the coordinates (f32 inputs, or raw Fix128 integers) are
scaled to a common power of two so every one is an integer, the broad phase is a sort and
sweep over exact integer boxes written here, and the narrow phase is exact orient3d signs on
Python integers.

<state>: lbs:<k> (frame k of the bin's body), a .f32 file (xyz f32), or a .r128 file
(u32 n, then n*3 little-endian i128 Fix128 raw = value * 2^64).
Exits non-zero when a state tests no (edge, triangle) pair at all.
Prints per state: proper (strict crossing), touching (a zero sign: on the plane / on an edge),
coplanar (a segment in the triangle's plane that meets it), and the proper pairs not present in the rest state (frame 0).
"""
import math
import struct
import sys


def read_bin(path):
    with open(path, 'rb') as f:
        b = f.read()
    nb, nbt, ns, nst, nf = struct.unpack_from('<5I', b, 0)
    o = 20
    tris = [struct.unpack_from('<3I', b, o + 12 * i) for i in range(nbt)]
    o += nbt * 12
    o += nst * 12
    frames = []
    for _ in range(nf):
        frames.append([struct.unpack_from('<3f', b, o + 12 * i) for i in range(nb)])
        o += nb * 12
        o += ns * 12
    if o != len(b):
        raise SystemExit(f'{path}: {len(b) - o} trailing bytes')
    return [tuple(t) for t in tris], frames


def to_ints_f32(points):
    """exact: every finite f32 is m * 2^e with a 24-bit m; scale all by one power of two"""
    k = 0
    for p in points:
        for x in p:
            if not math.isfinite(x):
                raise SystemExit('non-finite coordinate')
            if x != 0:
                k = max(k, 24 - math.frexp(x)[1])
    out = []
    for p in points:
        row = []
        for x in p:
            num, den = x.as_integer_ratio()  # den is a power of two
            if (1 << k) % den:
                raise SystemExit(f'coordinate {x!r} is not an f32 value')
            row.append(num * ((1 << k) // den))
        out.append(row)
    return out


def read_state(arg, frames):
    if arg.startswith('lbs:'):
        return to_ints_f32(frames[int(arg[4:])])
    if arg.endswith('.f32'):
        with open(arg, 'rb') as f:
            b = f.read()
        if len(b) % 12:
            raise SystemExit(f'{arg}: size {len(b)} is not a multiple of 12')
        return to_ints_f32([struct.unpack_from('<3f', b, 12 * i) for i in range(len(b) // 12)])
    if arg.endswith('.r128'):
        with open(arg, 'rb') as f:
            b = f.read()
        n = struct.unpack_from('<I', b, 0)[0]
        if len(b) != 4 + 48 * n:
            raise SystemExit(f'{arg}: size {len(b)} does not hold {n} points')
        return [[int.from_bytes(b[4 + 48 * i + 16 * k: 4 + 48 * i + 16 * k + 16], 'little', signed=True)
                 for k in range(3)] for i in range(n)]
    raise SystemExit('unknown state ' + arg)


def orient(a, b, c, d):
    ax, ay, az = a[0] - d[0], a[1] - d[1], a[2] - d[2]
    bx, by, bz = b[0] - d[0], b[1] - d[1], b[2] - d[2]
    cx, cy, cz = c[0] - d[0], c[1] - d[1], c[2] - d[2]
    v = ax * (by * cz - bz * cy) - ay * (bx * cz - bz * cx) + az * (bx * cy - by * cx)
    return (v > 0) - (v < 0)


def orient2(a, b, c):
    v = (b[0] - a[0]) * (c[1] - a[1]) - (b[1] - a[1]) * (c[0] - a[0])
    return (v > 0) - (v < 0)


def on_seg2(a, b, p):
    """p (collinear with a b) lies on the closed segment a b"""
    return min(a[0], b[0]) <= p[0] <= max(a[0], b[0]) and min(a[1], b[1]) <= p[1] <= max(a[1], b[1])


def segs_meet2(p, q, a, b):
    d1, d2, d3, d4 = orient2(a, b, p), orient2(a, b, q), orient2(p, q, a), orient2(p, q, b)
    if d1 * d2 < 0 and d3 * d4 < 0:
        return True
    return ((d1 == 0 and on_seg2(a, b, p)) or (d2 == 0 and on_seg2(a, b, q))
            or (d3 == 0 and on_seg2(p, q, a)) or (d4 == 0 and on_seg2(p, q, b)))


def coplanar_meet(p, q, a, b, c):
    """a segment in the plane of a b c: do the closed segment and the closed triangle meet?
    Exact: project on the two axes that drop the largest normal component."""
    ux, uy, uz = b[0] - a[0], b[1] - a[1], b[2] - a[2]
    vx, vy, vz = c[0] - a[0], c[1] - a[1], c[2] - a[2]
    n = (abs(uy * vz - uz * vy), abs(uz * vx - ux * vz), abs(ux * vy - uy * vx))
    drop = n.index(max(n))
    if n[drop] == 0:
        raise SystemExit('degenerate triangle (zero area)')
    keep = [k for k in range(3) if k != drop]
    P, Q, A, B, C = ([x[keep[0]], x[keep[1]]] for x in (p, q, a, b, c))
    s = orient2(A, B, C)
    for x in (P, Q):
        o = (orient2(A, B, x) * s, orient2(B, C, x) * s, orient2(C, A, x) * s)
        if min(o) >= 0:
            return True
    return segs_meet2(P, Q, A, B) or segs_meet2(P, Q, B, C) or segs_meet2(P, Q, C, A)


def seg_tri(p, q, a, b, c):
    """2 = proper crossing, 1 = touching (some zero sign, closed sets meet), 0 = apart,
    3 = coplanar segment that meets the triangle (reported separately)"""
    s1, s2 = orient(a, b, c, p), orient(a, b, c, q)
    if s1 == 0 and s2 == 0:
        return 3 if coplanar_meet(p, q, a, b, c) else 0
    if s1 * s2 > 0:
        return 0
    t1, t2, t3 = orient(p, q, a, b), orient(p, q, b, c), orient(p, q, c, a)
    if (t1 >= 0 and t2 >= 0 and t3 >= 0) or (t1 <= 0 and t2 <= 0 and t3 <= 0):
        if s1 != 0 and s2 != 0 and t1 != 0 and t2 != 0 and t3 != 0:
            return 2
        return 1
    return 0


def edges_of(tris):
    return sorted({tuple(sorted(e)) for t in tris for e in ((t[0], t[1]), (t[1], t[2]), (t[2], t[0]))})


def box(points, ids):
    return [min(points[i][k] for i in ids) for k in range(3)], [max(points[i][k] for i in ids) for k in range(3)]


def candidates(points, tris, edges):
    """(edge index, triangle index) pairs whose closed integer boxes overlap on all 3 axes and
    that share no vertex; sort and sweep on x"""
    items = []
    for i, e in enumerate(edges):
        lo, hi = box(points, e)
        items.append((lo[0], 0, i, lo, hi))
    for j, t in enumerate(tris):
        lo, hi = box(points, t)
        items.append((lo[0], 1, j, lo, hi))
    items.sort(key=lambda r: (r[0], r[1], r[2]))
    active_e, active_t = [], []
    out = []
    for x0, kind, idx, lo, hi in items:
        active_e = [a for a in active_e if a[2][0] >= x0]
        active_t = [a for a in active_t if a[2][0] >= x0]
        others = active_t if kind == 0 else active_e
        for oidx, olo, ohi in others:
            if lo[1] <= ohi[1] and olo[1] <= hi[1] and lo[2] <= ohi[2] and olo[2] <= hi[2]:
                e, t = (idx, oidx) if kind == 0 else (oidx, idx)
                if not (set(edges[e]) & set(tris[t])):
                    out.append((e, t))
        (active_e if kind == 0 else active_t).append((idx, lo, hi))
    out.sort()
    return out


def count(points, tris, edges):
    pairs = candidates(points, tris, edges)
    proper, touch, copl = set(), 0, 0
    for e, t in pairs:
        p, q = points[edges[e][0]], points[edges[e][1]]
        a, b, c = points[tris[t][0]], points[tris[t][1]], points[tris[t][2]]
        r = seg_tri(p, q, a, b, c)
        if r == 2:
            proper.add((e, t))
        elif r == 1:
            touch += 1
        elif r == 3:
            copl += 1
    return proper, touch, copl, len(pairs)


def main():
    if len(sys.argv) < 3:
        # a .bin with no state compares nothing: refuse instead of exiting 0
        print(__doc__, file=sys.stderr)
        sys.exit(2)
    tris, frames = read_bin(sys.argv[1])
    edges = edges_of(tris)
    rest, _, _, _ = count(to_ints_f32(frames[0]), tris, edges)
    print(f'mesh tris {len(tris)} edges {len(edges)} rest proper {len(rest)}', flush=True)
    for arg in sys.argv[2:]:
        pts = read_state(arg, frames)
        pr, tc, cp, nc = count(pts, tris, edges)
        if nc == 0:
            # a state in which no (edge, triangle) pair was even tested is a count of nothing,
            # not a count of zero
            sys.exit(f'{arg}: no edge-triangle pair tested')
        print(f'{arg} candidates {nc} proper {len(pr)} touching {tc} coplanar {cp} '
              f'proper_not_in_rest {len(pr - rest)} tris_pierced {len({t for _, t in pr})}', flush=True)


if __name__ == '__main__':
    main()
