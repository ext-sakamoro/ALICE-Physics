import sys; sys.path.insert(0, sys.argv[1])
from static_xcount import seg_tri
A, B, C = (0, 0, 0), (10, 0, 0), (0, 10, 0)
assert seg_tri((1, 1, -1), (1, 1, 1), A, B, C) == 2          # through the inside
assert seg_tri((1, 1, 1), (1, 1, 2), A, B, C) == 0           # above
assert seg_tri((20, 20, -1), (20, 20, 1), A, B, C) == 0      # misses outside the triangle
assert seg_tri((5, 0, -1), (5, 0, 1), A, B, C) == 1          # through the edge AB
assert seg_tri((1, 1, 0), (1, 1, 5), A, B, C) == 1           # ends on the face
assert seg_tri((1, 1, 0), (2, 2, 0), A, B, C) == 3           # coplanar
# one raw unit apart: just inside vs just outside the hypotenuse x+y=10 at scale 2^64
S = 2 ** 64
a, b, c = (0, 0, 0), (10 * S, 0, 0), (0, 10 * S, 0)
assert seg_tri((5 * S - 1, 5 * S, -1), (5 * S - 1, 5 * S, 1), a, b, c) == 2   # inside by 1 unit
assert seg_tri((5 * S - 1, 5 * S - 1, -1), (5 * S - 1, 5 * S - 1, 1), a, b, c) == 2   # inside by 2 units
assert seg_tri((5 * S, 5 * S + 1, -1), (5 * S, 5 * S + 1, 1), a, b, c) == 0           # outside by 1 unit
assert seg_tri((5 * S, 5 * S, -1), (5 * S, 5 * S, 1), a, b, c) == 1                   # on the edge exactly
print('SEG_TRI OK 9')
