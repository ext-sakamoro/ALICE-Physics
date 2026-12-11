//! Oracles for the self-contact offender rule (continuous detection + end-pose side check).
//!
//! Definitions under test (closed form, no solver step; self-contact repair off so only
//! the counter is measured):
//!
//! - A pair is an offender when the continuous test finds it within the near-miss
//!   tolerance during the frame **and** the end pose holds a static edge-triangle
//!   intersection in the pair's neighbourhood (the hit triangle plus its 1-ring, or the
//!   triangles incident to the hit edges) that was not already there in the start pose.
//! - Static intersections already present in the start pose that still intersect at the
//!   end are carried: each counts 1.
//! - The count is the number of distinct offender primitive pairs (vertex-triangle,
//!   edge-edge) plus the carried entries.
//!
//! Author: Moroya Sakamoto

#![cfg(feature = "std")]

use alice_physics_core::cloth::Cloth;
use alice_physics_core::math::{Fix128, Vec3Fix};

fn v(x: i64, y: i64, z: i64) -> Vec3Fix {
    Vec3Fix::from_int(x, y, z)
}

fn q(x: (i64, i64), y: (i64, i64), z: (i64, i64)) -> Vec3Fix {
    Vec3Fix::new(
        Fix128::from_ratio(x.0, x.1),
        Fix128::from_ratio(y.0, y.1),
        Fix128::from_ratio(z.0, z.1),
    )
}

fn mesh(positions: Vec<Vec3Fix>, triangles: Vec<[usize; 3]>) -> Cloth {
    let mut c = Cloth::from_mesh(positions, triangles, Fix128::ONE);
    c.config.gravity = Vec3Fix::ZERO;
    c.config.self_collision = false;
    c.config.self_collision_distance = Fix128::from_ratio(1, 4);
    c
}

/// A horizontal triangle `T` sweeps up past a vertex `p` that does not move.
///
/// `T = (-2,-2,z) (2,-2,z) (0,3,z)` with `z: -1 -> +1`; `P = (p, q, r)` lies in the plane
/// `y = 0` with `p = (0,0,0)`, `q = (-1,0,4)`, `r = (1,0,4)`. At the end both edges `pq`
/// and `pr` cross `z = 1` at `(-1/4,0,1)` and `(1/4,0,1)`, inside `T`: `p` is below the
/// sheet `T` while `q`, `r` are above it. `T`'s vertices stay at `y = -2, -2, 3` (never on
/// `P`'s plane) and `T`'s edges cross `y = 0` at `x = ±6/5`, outside `P`'s span
/// `|x| <= 1/4` at `z <= 1`: no other pair meets. Offenders: the single vertex-triangle
/// pair `(p, T)`.
///
/// The chord of a vertex that does not move is a point, so a test that only sweeps
/// vertex chords against the end triangle never sees this crossing.
#[test]
fn a_triangle_that_sweeps_past_a_still_vertex_is_one_offender() {
    let start = vec![
        v(-2, -2, -1),
        v(2, -2, -1),
        v(0, 3, -1),
        v(0, 0, 0),
        v(-1, 0, 4),
        v(1, 0, 4),
    ];
    let mut cloth = mesh(start.clone(), vec![[0, 1, 2], [3, 4, 5]]);
    for i in 0..3 {
        cloth.positions[i].z = Fix128::ONE;
    }
    assert_eq!(cloth.remaining_self_contact_crossings(&start), 1);
}

/// The same scene, `T` stopping just short of `p`: it rises to `z = -1/1024`, below the
/// vertex by less than the near-miss tolerance of the continuous test but without any
/// intersection at the end (both edges of `P` start at `p`, above `T`). Not an offender.
#[test]
fn a_triangle_that_stops_just_short_of_a_vertex_is_not_an_offender() {
    let start = vec![
        v(-2, -2, -1),
        v(2, -2, -1),
        v(0, 3, -1),
        v(0, 0, 0),
        v(-1, 0, 4),
        v(1, 0, 4),
    ];
    let mut cloth = mesh(start.clone(), vec![[0, 1, 2], [3, 4, 5]]);
    for i in 0..3 {
        cloth.positions[i].z = Fix128::from_ratio(-1, 1 << 30);
    }
    assert_eq!(cloth.remaining_self_contact_crossings(&start), 0);
}

/// A vertex passes through `T` and ends under the neighbour `T'` (sharing edge `bc`).
///
/// Sheet in `z = 0`: `a = (-2,-2)`, `b = (2,-2)`, `c = (0,2)`, `d = (4,2)`,
/// `T = (a,b,c)`, `T' = (b,d,c)`. `p: (-1,-1,1) -> (2,1,-1)` crosses `z = 0` at `t = 1/2`
/// at `(1/2,0)`, inside `T` (edge `bc` is at `x = 1` for `y = 0`); `p`'s end `(2,1)` is
/// inside `T'` (`x in [1/2, 7/2]` at `y = 1`). `q = (3/2,1,3)`, `r = (5/2,1,3)` stay put.
/// End pose: `pq` and `pr` cross `z = 0` at `(15/8,1)` and `(17/8,1)`, inside `T'`.
///
/// Offenders (closed form): the vertex-triangle pair `(p, T)` (hit inside `T`, its
/// end-side evidence is in `T'`, in `T`'s 1-ring), and the two edge-edge pairs
/// `(pq, bc)` and `(pr, bc)` (the points where `pq` and `pr` meet the sheet move from
/// `(1/2,0)` across the line `bc` to `T'`). Judging the end side against `T` alone loses
/// the first: 3, not 2.
#[test]
fn a_vertex_that_crosses_a_triangle_and_ends_beyond_its_edge_is_an_offender() {
    let start = vec![
        v(-2, -2, 0),
        v(2, -2, 0),
        v(0, 2, 0),
        v(4, 2, 0),
        v(-1, -1, 1),
        q((3, 2), (1, 1), (3, 1)),
        q((5, 2), (1, 1), (3, 1)),
    ];
    let mut cloth = mesh(start.clone(), vec![[0, 1, 2], [1, 3, 2], [4, 5, 6]]);
    cloth.positions[4] = v(2, 1, -1);
    assert_eq!(cloth.remaining_self_contact_crossings(&start), 3);
}

/// A triangle already pierces the sheet at the start; its lower vertex rises to touch the
/// sheet from below (stops `2^-30` under it, inside the near-miss tolerance) without
/// crossing. The touching pair `(w, S)` finds an end-pose intersection in its
/// neighbourhood (its own edge `w u1` through `S`), but that intersection was already
/// there at the start: the pair is not an offender. The old intersection is carried and
/// counts 1; treating the touch as an offender as well would give 2.
///
/// Sheet `S = (a,b,c)` in `z = 0`: `a = (-4,-4)`, `b = (4,-4)`, `c = (0,4)` (at `y = -1` it
/// spans `|x| <= 5/2`). `U = (w,u1,u2)`: `w: (-2,-1,-1) -> (-2,-1,-2^-30)`,
/// `u1 = (-2,-1,3)`, `u2 = (-6,-1,-3)`. Only `w u1` crosses `z = 0` (at `(-2,-1)`, inside
/// `S`), in both poses: `w u2` stays below, `u1 u2` crosses at `x = -4`, outside `S`.
#[test]
fn a_touch_next_to_an_old_intersection_is_not_an_offender() {
    let start = vec![
        v(-4, -4, 0),
        v(4, -4, 0),
        v(0, 4, 0),
        v(-2, -1, -1),
        v(-2, -1, 3),
        v(-6, -1, -3),
    ];
    let mut cloth = mesh(start.clone(), vec![[0, 1, 2], [3, 4, 5]]);
    cloth.positions[3].z = Fix128::from_ratio(-1, 1 << 30);
    assert_eq!(cloth.remaining_self_contact_crossings(&start), 1);
}

/// A sheet that starts tangled and does not move: the one edge-triangle intersection
/// (`u0 u1` through `S` at `(-2,-1)`; `u0 u2` stays below, `u1 u2` crosses at `x = -4`,
/// outside `S`) is carried and counts 1 even though nothing moved during the frame.
#[test]
fn a_tangle_present_at_the_start_is_counted() {
    let start = vec![
        v(-4, -4, 0),
        v(4, -4, 0),
        v(0, 4, 0),
        v(-2, -1, -1),
        v(-2, -1, 3),
        v(-6, -1, -3),
    ];
    let cloth = mesh(start.clone(), vec![[0, 1, 2], [3, 4, 5]]);
    assert_eq!(cloth.remaining_self_contact_crossings(&start), 1);
}

/// A vertex adjacent to `T`'s 1-ring near a fold, approaching without crossing: the
/// static check must not count the triangles that contain the tested edge's endpoints
/// (an edge `(p, s)` touches every triangle incident to `s` at `s`).
///
/// Fold: `T = (a,b,c)` in `z = 0` and `F = (b,c,s)` folded up to `s = (2,2,2)`. Vertex `p`
/// shares the triangle `G = (p, s, c)` with `s` and `c`, and descends toward `T` from
/// `(0,0,1)` to `(0,0,2^-30)` without crossing.
#[test]
fn an_adjacent_vertex_near_a_fold_is_not_an_offender() {
    let start = vec![
        v(-2, -2, 0),
        v(2, -2, 0),
        v(0, 2, 0),
        v(2, 2, 2),
        v(0, 0, 1),
    ];
    let mut cloth = mesh(start.clone(), vec![[0, 1, 2], [1, 2, 3], [4, 3, 2]]);
    cloth.positions[4].z = Fix128::from_ratio(1, 1 << 30);
    assert_eq!(cloth.remaining_self_contact_crossings(&start), 0);
}

/// A small triangle passes cleanly through a sheet in one frame: at the end it is
/// entirely on the other side and nothing intersects. Under the end-pose definition it
/// is not an offender (the pass-through is reported by a separate count, not here).
///
/// Sheet in `z = 0` as above; the triangle `(-1,0,z) (1,0,z) (0,1,z)` moves from `z = 1`
/// to `z = -1`.
#[test]
fn a_clean_pass_through_is_not_an_offender() {
    let start = vec![
        v(-4, -4, 0),
        v(4, -4, 0),
        v(0, 4, 0),
        v(-1, 0, 1),
        v(1, 0, 1),
        v(0, 1, 1),
    ];
    let mut cloth = mesh(start.clone(), vec![[0, 1, 2], [3, 4, 5]]);
    for i in 3..6 {
        cloth.positions[i].z = Fix128::NEG_ONE;
    }
    assert_eq!(cloth.remaining_self_contact_crossings(&start), 0);
}

/// Two triangles cross edge over edge (the `x_crossing` layout): `T0 = (-1,0,0) (1,0,0)
/// (0,-8,0)` in `z = 0`, `T1 = (0,y,-1) (0,y,1) (0,y+8,0)` in `x = 0` with `y: 1/2 -> -1/4`.
/// At the end edge `(0,1)` meets `T1` at `(0,0,0)` and edge `(3,4)` meets `T0` at
/// `(0,-1/4,0)`: one segment of `T0` and `T1` with one endpoint from each, keyed as the
/// edge pair `((0,1),(3,4))`. Frame 1 (the crossing) counts 1; frame 2 with nothing
/// moving carries the same key and counts 1 again. Keying carried entries by
/// intersection would count 2 in frame 2.
#[test]
fn a_pair_that_stays_crossed_counts_the_same_in_the_next_frame() {
    let pose = |y: Fix128| {
        vec![
            v(-1, 0, 0),
            v(1, 0, 0),
            v(0, -8, 0),
            Vec3Fix::new(Fix128::ZERO, y, Fix128::NEG_ONE),
            Vec3Fix::new(Fix128::ZERO, y, Fix128::ONE),
            Vec3Fix::new(Fix128::ZERO, y + Fix128::from_int(8), Fix128::ZERO),
        ]
    };
    let before = pose(Fix128::from_ratio(1, 2));
    let after = pose(Fix128::from_ratio(-1, 4));
    let mut cloth = mesh(before.clone(), vec![[0, 1, 2], [3, 4, 5]]);
    cloth.positions.clone_from(&after);
    assert_eq!(
        cloth.remaining_self_contact_crossings(&before),
        1,
        "frame 1 (the crossing)"
    );
    assert_eq!(
        cloth.remaining_self_contact_crossings(&after),
        1,
        "frame 2 (stays crossed, nothing moves)"
    );
}

/// A triangle folded through its own neighbour: `A = (s,a1,a2)` in `z = 0` with
/// `s = (0,0,0)`, `a1 = (4,0,0)`, `a2 = (0,4,0)`; `B = (s,b1,b2)` with `b1 = (1,1,-1)`,
/// `b2 = (2,1,1)`. The edge `b1 b2` crosses `z = 0` at `(3/2,1)`, inside `A`; the edges
/// `s b1` and `s b2` touch `A` only at the shared vertex. The segment of `A` and `B` runs
/// from `s` to that point: one fold key, present at the start and still at the end
/// (nothing moves), counted 1.
#[test]
fn a_fold_through_its_own_neighbour_counts_one() {
    let start = vec![
        v(0, 0, 0),
        v(4, 0, 0),
        v(0, 4, 0),
        v(1, 1, -1),
        v(2, 1, 1),
    ];
    let cloth = mesh(start.clone(), vec![[0, 1, 2], [0, 3, 4]]);
    assert_eq!(cloth.remaining_self_contact_crossings(&start), 1);
}
