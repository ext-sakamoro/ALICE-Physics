"""Tests of scripts/static_xcount.py: the exact segment-triangle sign test, the pair counts on
hand-built scenes with a known answer, and the refusal of a state that tested no pair.

Run: python scripts/test_static_xcount.py (standard library only).
"""
import os
import struct
import subprocess
import sys
import tempfile
import unittest

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)

import random  # noqa: E402

from static_xcount import candidates, count, edges_of, seg_tri  # noqa: E402


def scene(points, tris):
    tris = [tuple(t) for t in tris]
    return count([list(p) for p in points], tris, edges_of(tris))


class SegTri(unittest.TestCase):
    A, B, C = (0, 0, 0), (10, 0, 0), (0, 10, 0)

    def test_signs(self):
        A, B, C = self.A, self.B, self.C
        self.assertEqual(seg_tri((1, 1, -1), (1, 1, 1), A, B, C), 2)  # through the inside
        self.assertEqual(seg_tri((1, 1, 1), (1, 1, 2), A, B, C), 0)  # above
        self.assertEqual(seg_tri((20, 20, -1), (20, 20, 1), A, B, C), 0)  # outside the triangle
        self.assertEqual(seg_tri((5, 0, -1), (5, 0, 1), A, B, C), 1)  # through the edge AB
        self.assertEqual(seg_tri((1, 1, 0), (1, 1, 5), A, B, C), 1)  # ends on the face
        self.assertEqual(seg_tri((1, 1, 0), (2, 2, 0), A, B, C), 3)  # coplanar, inside
        self.assertEqual(seg_tri((20, 20, 0), (30, 20, 0), A, B, C), 0)  # coplanar, apart
        self.assertEqual(seg_tri((5, 5, 0), (9, 9, 0), A, B, C), 3)  # coplanar, from the hypotenuse
        self.assertEqual(seg_tri((-1, 5, 0), (1, 5, 0), A, B, C), 3)  # coplanar, across edge CA

    def test_one_raw_unit_at_fix128_scale(self):
        S = 2 ** 64
        a, b, c = (0, 0, 0), (10 * S, 0, 0), (0, 10 * S, 0)
        x = 5 * S
        self.assertEqual(seg_tri((x - 1, x, -1), (x - 1, x, 1), a, b, c), 2)  # inside by 1 unit
        self.assertEqual(seg_tri((x, x + 1, -1), (x, x + 1, 1), a, b, c), 0)  # outside by 1 unit
        self.assertEqual(seg_tri((x, x, -1), (x, x, 1), a, b, c), 1)  # on the edge exactly


class Counts(unittest.TestCase):
    def test_parallel_sheets_close_together_count_zero(self):
        # B is tilted so the boxes overlap (the pairs are tested): its plane z = 1 - 2(y-1)/19
        # meets z = 0 at y = 10.5, beyond A (y <= 8), and A's plane at x + y = 21, beyond A
        pts = [(0, 0, 0), (8, 0, 0), (0, 8, 0), (1, 1, 1), (7, 1, 1), (20, 20, -1)]
        proper, touch, copl, tested = scene(pts, [[0, 1, 2], [3, 4, 5]])
        self.assertGreater(tested, 0)
        self.assertEqual((len(proper), touch, copl), (0, 0, 0))

    def test_fold_through_its_neighbour_counts_one(self):
        # A = (s, a1, a2) in z = 0, B = (s, b1, b2): edge b1 b2 crosses z = 0 at (3/2, 1),
        # inside A; the edges at the shared vertex s are skipped
        pts = [(0, 0, 0), (4, 0, 0), (0, 4, 0), (1, 1, -1), (2, 1, 1)]
        proper, touch, copl, tested = scene(pts, [[0, 1, 2], [0, 3, 4]])
        self.assertGreater(tested, 0)
        self.assertEqual(len(proper), 1)
        self.assertEqual(touch, 0)

    def test_vertex_poking_through_two_sheets_counts_six(self):
        # apex v = (0,0,-4) under a ring of 3 points at z = 4: every fan edge crosses the
        # sheet at z = 0 and the sheet at z = 2 well inside both: 3 edges x 2 sheets = 6
        pts = [
            (-40, -40, 0), (40, -40, 0), (0, 40, 0),
            (-40, -40, 2), (40, -40, 2), (0, 40, 2),
            (0, 0, -4), (4, 0, 4), (-2, 3, 4), (-2, -3, 4),
        ]
        tris = [[0, 1, 2], [3, 4, 5], [6, 7, 8], [6, 8, 9], [6, 9, 7]]
        proper, touch, copl, tested = scene(pts, tris)
        self.assertEqual(len(proper), 6)
        self.assertEqual(touch, 0)
        self.assertEqual(copl, 0)
        self.assertEqual({t for _, t in proper}, {0, 1})


class BroadPhase(unittest.TestCase):
    def test_sweep_finds_every_box_overlap(self):
        # integer boxes on a coarse lattice, so many boxes touch exactly at a face; the sweep
        # must return exactly the all-pairs closed-box overlaps that share no vertex
        rng = random.Random(7)
        pts = [[rng.randrange(0, 12) for _ in range(3)] for _ in range(150)]
        tris = []
        while len(tris) < 50:
            t = tuple(rng.sample(range(len(pts)), 3))
            if t not in tris:
                tris.append(t)
        edges = edges_of(tris)
        brute = []
        for e, (i, j) in enumerate(edges):
            for t, tri in enumerate(tris):
                if {i, j} & set(tri):
                    continue
                if all(min(pts[i][k], pts[j][k]) <= max(pts[v][k] for v in tri)
                       and min(pts[v][k] for v in tri) <= max(pts[i][k], pts[j][k]) for k in range(3)):
                    brute.append((e, t))
        got = candidates(pts, tris, edges)
        self.assertGreater(len(brute), 100)
        self.assertEqual(got, sorted(brute))


def write_two_far_triangles(path):
    T = [(0, 1, 2), (3, 4, 5)]
    V = [(0, 0, 0), (1, 0, 0), (0, 1, 0), (100, 100, 100), (101, 100, 100), (100, 101, 100)]
    b = struct.pack('<5I', len(V), len(T), 0, 0, 1)
    b += b''.join(struct.pack('<3I', *t) for t in T)
    b += b''.join(struct.pack('<3f', *p) for p in V)
    with open(path, 'wb') as f:
        f.write(b)


class NothingTested(unittest.TestCase):
    def test_no_state_argument_exits_2(self):
        # a .bin alone names no state, so nothing is compared: exit 2, not 0
        with tempfile.TemporaryDirectory() as d:
            path = os.path.join(d, 'two.bin')
            write_two_far_triangles(path)
            r = subprocess.run([sys.executable, os.path.join(HERE, 'static_xcount.py'), path],
                               capture_output=True, text=True)
        self.assertEqual(r.returncode, 2, r.stdout + r.stderr)
        self.assertEqual(r.stdout, '')

    def test_a_state_with_no_pair_tested_fails(self):
        # two triangles far apart: no candidate pair, so the state must be refused
        T = [(0, 1, 2), (3, 4, 5)]
        V = [(0, 0, 0), (1, 0, 0), (0, 1, 0), (100, 100, 100), (101, 100, 100), (100, 101, 100)]
        b = struct.pack('<5I', len(V), len(T), 0, 0, 1)
        b += b''.join(struct.pack('<3I', *t) for t in T)
        b += b''.join(struct.pack('<3f', *p) for p in V)
        with tempfile.TemporaryDirectory() as d:
            path = os.path.join(d, 'two.bin')
            with open(path, 'wb') as f:
                f.write(b)
            r = subprocess.run([sys.executable, os.path.join(HERE, 'static_xcount.py'), path, 'lbs:0'],
                               capture_output=True, text=True)
        self.assertNotEqual(r.returncode, 0, r.stdout + r.stderr)
        self.assertIn('no edge-triangle pair tested', r.stderr)


if __name__ == '__main__':
    unittest.main()
