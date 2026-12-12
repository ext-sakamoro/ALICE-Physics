"""static_xcount.py <frames.bin> <state> [<state> ...]

Independent oracle (not the cloth predicates): the number of (mesh edge, triangle) pairs that
intersect in a static state, decided exactly on integers (Baraff-Witkin-Kass 2003 / IPC's
assertion: an intersection-free state has zero). An edge sharing a vertex with the triangle is
skipped. Broad phase in f64 with a generous pad; the narrow phase is exact orient3d signs on
Python ints (the f32 inputs, or raw Fix128 integers, scaled to a common power of two).

<state>: lbs:<k> (frame k of the bin's body), a .f32 file (xyz f32), or a .r128 file
(u32 n, then n*3 little-endian i128 Fix128 raw = value * 2^64).
Exits non-zero when a state tests no (edge, triangle) pair at all.
Prints per state: proper (strict crossing), touching (a zero sign: on the plane / on an edge),
and the proper pairs not present in the rest state (frame 0).
"""
import sys, struct
import numpy as np
from scipy.spatial import cKDTree


def read_bin(path):
    b = open(path, 'rb').read()
    nb, nbt, ns, nst, nf = struct.unpack_from('<5I', b, 0)
    o = 20
    T = np.frombuffer(b, '<u4', nbt * 3, o).reshape(-1, 3).astype(np.int64); o += nbt * 12
    o += nst * 12
    frames = []
    for _ in range(nf):
        frames.append(np.frombuffer(b, '<f4', nb * 3, o).reshape(-1, 3)); o += nb * 12
        o += ns * 12
    assert o == len(b)
    return T, frames


def to_ints_f32(V):
    """exact: every f32 is m * 2^e; scale all by one power of two so each is an integer"""
    V = np.asarray(V, np.float32).astype(np.float64)
    nz = V[V != 0]
    _, e = np.frexp(nz)  # nz = f * 2^e, f in [0.5,1), 24-bit mantissa
    K = int(max(0, (24 - e).max())) if len(nz) else 0
    S = float(2 ** K)
    out = [[int(x * S) for x in row] for row in V.tolist()]  # x*2^K exact, int() exact
    for r, row in zip(out, V.tolist()):
        for a, x in zip(r, row):
            assert a == x * S
    return out, V


def read_state(arg, frames):
    if arg.startswith('lbs:'):
        V = frames[int(arg[4:])]
        return to_ints_f32(V)
    if arg.endswith('.f32'):
        return to_ints_f32(np.fromfile(arg, '<f4').reshape(-1, 3))
    if arg.endswith('.r128'):
        b = open(arg, 'rb').read()
        n = struct.unpack_from('<I', b, 0)[0]
        ints = [[int.from_bytes(b[4 + 48 * i + 16 * k: 4 + 48 * i + 16 * k + 16], 'little', signed=True) for k in range(3)] for i in range(n)]
        V = np.array(ints, dtype=object).astype(np.float64) / 2.0 ** 64
        return ints, V
    raise SystemExit('unknown state ' + arg)


def orient(a, b, c, d):
    ax, ay, az = a[0] - d[0], a[1] - d[1], a[2] - d[2]
    bx, by, bz = b[0] - d[0], b[1] - d[1], b[2] - d[2]
    cx, cy, cz = c[0] - d[0], c[1] - d[1], c[2] - d[2]
    v = ax * (by * cz - bz * cy) - ay * (bx * cz - bz * cx) + az * (bx * cy - by * cx)
    return (v > 0) - (v < 0)


def seg_tri(p, q, a, b, c):
    """2 = proper crossing, 1 = touching (some zero sign, closed sets meet), 0 = apart"""
    s1, s2 = orient(a, b, c, p), orient(a, b, c, q)
    if s1 * s2 > 0 or (s1 == 0 and s2 == 0):
        # coplanar segment: counted as touching only if it meets; a conservative test is not
        # needed for the counts here, report it separately
        return 3 if s1 == 0 and s2 == 0 else 0
    t1, t2, t3 = orient(p, q, a, b), orient(p, q, b, c), orient(p, q, c, a)
    if (t1 >= 0 and t2 >= 0 and t3 >= 0) or (t1 <= 0 and t2 <= 0 and t3 <= 0):
        if s1 != 0 and s2 != 0 and t1 != 0 and t2 != 0 and t3 != 0:
            return 2
        return 1
    return 0


def edges_of(T):
    E = np.sort(np.concatenate([T[:, [0, 1]], T[:, [1, 2]], T[:, [2, 0]]]), 1)
    return np.unique(E, axis=0)


def candidates(V, T, E):
    C = V[T].mean(1)
    Rt = np.linalg.norm(V[T] - C[:, None], axis=2).max(1)
    M = V[E].mean(1)
    Re = np.linalg.norm(V[E[:, 0]] - V[E[:, 1]], axis=1) / 2
    tree = cKDTree(C)
    pad = 1e-9
    TL, TH = V[T].min(1) - pad, V[T].max(1) + pad
    out_e, out_t = [], []
    # chunked so the candidate lists stay bounded (the ball radius uses the largest triangle)
    for c0 in range(0, len(E), 2048):
        c1 = min(len(E), c0 + 2048)
        lists = tree.query_ball_point(M[c0:c1], Re[c0:c1] + Rt.max() + pad)
        ei = np.fromiter((c0 + k for k, L in enumerate(lists) for _ in L), np.int64)
        ti = np.fromiter((t for L in lists for t in L), np.int64)
        if len(ei) == 0:
            continue
        # exact-safe box filter: boxes padded by an absolute 1e-9 m (f64 error of f32/Fix128 data is far below)
        lo_e = np.minimum(V[E[ei, 0]], V[E[ei, 1]]); hi_e = np.maximum(V[E[ei, 0]], V[E[ei, 1]])
        ok = ((lo_e <= TH[ti]) & (TL[ti] <= hi_e)).all(1)
        ok &= ~((E[ei][:, :, None] == T[ti][:, None, :]).any((1, 2)))
        out_e.append(ei[ok]); out_t.append(ti[ok])
    if not out_e:
        return np.zeros(0, np.int64), np.zeros(0, np.int64)
    return np.concatenate(out_e), np.concatenate(out_t)


def count(ints, V, T, E):
    ei, ti = candidates(V, T, E)
    proper, touch, copl = set(), 0, 0
    for e, t in zip(ei.tolist(), ti.tolist()):
        p, q = ints[E[e, 0]], ints[E[e, 1]]
        a, b, c = ints[T[t, 0]], ints[T[t, 1]], ints[T[t, 2]]
        r = seg_tri(p, q, a, b, c)
        if r == 2:
            proper.add((e, t))
        elif r == 1:
            touch += 1
        elif r == 3:
            copl += 1
    return proper, touch, copl, len(ei)


def main():
    T, frames = read_bin(sys.argv[1])
    E = edges_of(T)
    rest_i, rest_v = to_ints_f32(frames[0])
    rest, _, _, _ = count(rest_i, rest_v, T, E)
    print(f'mesh tris {len(T)} edges {len(E)} rest proper {len(rest)}', flush=True)
    for arg in sys.argv[2:]:
        ints, V = read_state(arg, frames)
        pr, tc, cp, nc = count(ints, V, T, E)
        if nc == 0:
            # a state in which no (edge, triangle) pair was even tested is a count of nothing,
            # not a count of zero
            sys.exit(f'{arg}: no edge-triangle pair tested')
        tris_hit = len({t for _, t in pr})
        print(f'{arg} candidates {nc} proper {len(pr)} touching {tc} coplanar {cp} '
              f'proper_not_in_rest {len(pr - rest)} tris_pierced {tris_hit}', flush=True)


if __name__ == '__main__':
    main()
