//! Oracles for `Cloth::remaining_self_contact_crossings` (previously without a
//! production caller): the count of "the cloth passed through itself this frame" events.
//!
//! Geometry (closed form): a flat sheet in the plane `y = 0`. A vertex whose frame chord
//! `start -> end` crosses that plane inside a non-incident triangle is a vertex-face
//! crossing; a chord that stays on one side, or an undisturbed frame (`start == end`),
//! has none.
//!
//! Author: Moroya Sakamoto

#![cfg(feature = "std")]

use alice_physics_core::cloth::Cloth;
use alice_physics_core::math::{Fix128, Vec3Fix};

fn sheet() -> Cloth {
    // 5 x 5 particles on the plane y = 0 spanning [0, 4]^2, spacing 1
    Cloth::new_grid(
        Vec3Fix::ZERO,
        Fix128::from_int(4),
        Fix128::from_int(4),
        5,
        5,
        Fix128::from_ratio(1, 100),
    )
}

fn fx(x: f64, y: f64, z: f64) -> Vec3Fix {
    Vec3Fix::new(
        Fix128::from_f64(x),
        Fix128::from_f64(y),
        Fix128::from_f64(z),
    )
}

#[test]
fn an_undisturbed_frame_has_no_crossings() {
    let cloth = sheet();
    let start = cloth.positions.clone();
    assert_eq!(cloth.remaining_self_contact_crossings(&start), 0);
}

#[test]
fn a_vertex_pushed_through_a_distant_triangle_is_counted() {
    // particle 0 sits at the (0, 0) corner; carry it from above the sheet to below it at
    // (3.3, y, 3.3), inside a triangle it does not share a vertex with
    let mut cloth = sheet();
    let start = {
        let mut s = cloth.positions.clone();
        s[0] = fx(3.3, 1.0, 3.3);
        s
    };
    cloth.positions[0] = fx(3.3, -1.0, 3.3);
    assert!(cloth.remaining_self_contact_crossings(&start) >= 1);
}

#[test]
fn a_chord_that_stays_above_the_sheet_is_not_a_crossing() {
    let mut cloth = sheet();
    let start = {
        let mut s = cloth.positions.clone();
        s[0] = fx(3.3, 2.0, 3.3);
        s
    };
    cloth.positions[0] = fx(3.3, 0.5, 3.3); // never reaches y = 0
    assert_eq!(cloth.remaining_self_contact_crossings(&start), 0);
}

#[test]
fn the_count_is_symmetric_in_the_direction_of_the_pierce() {
    let down = {
        let mut cloth = sheet();
        let mut s = cloth.positions.clone();
        s[0] = fx(3.3, 1.0, 3.3);
        cloth.positions[0] = fx(3.3, -1.0, 3.3);
        cloth.remaining_self_contact_crossings(&s)
    };
    let up = {
        let mut cloth = sheet();
        let mut s = cloth.positions.clone();
        s[0] = fx(3.3, -1.0, 3.3);
        cloth.positions[0] = fx(3.3, 1.0, 3.3);
        cloth.remaining_self_contact_crossings(&s)
    };
    assert!(down >= 1);
    assert_eq!(down, up);
}

#[test]
fn a_start_snapshot_shorter_than_the_cloth_is_tolerated() {
    // only the first `start.len()` particles are examined (documented `min`)
    let cloth = sheet();
    let short = cloth.positions[..3].to_vec();
    let r = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
        cloth.remaining_self_contact_crossings(&short)
    }));
    assert_eq!(r.expect("a short snapshot must not panic"), 0);
    let empty: Vec<Vec3Fix> = Vec::new();
    let r = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
        cloth.remaining_self_contact_crossings(&empty)
    }));
    assert_eq!(r.expect("an empty snapshot must not panic"), 0);
}

#[test]
fn a_pinned_triangle_moved_through_a_pinned_triangle_counts_each_vertex_once() {
    // Two separate triangles, every particle pinned. In one step, `move_pin` carries the
    // small triangle B = [3, 4, 5] straight down from y = 1 to y = -1 through the large
    // triangle A = [0, 1, 2] in y = 0. Closed form: each of B's three vertices moves on a
    // vertical chord that crosses y = 0 at (x, z) with x + z < 4, inside A, once, and
    // nothing else meets (B stays inside A's footprint, A does not move). Start and end
    // poses do not intersect, so all 3 come from the frame events. The continuous test
    // behind the repair skips pairs whose four particles are all pinned, so this count
    // must not depend on it.
    let p = |x: i64, y: i64, z: i64, d: i64| {
        Vec3Fix::new(
            Fix128::from_ratio(x, d),
            Fix128::from_ratio(y, d),
            Fix128::from_ratio(z, d),
        )
    };
    let above = [p(2, 2, 2, 2), p(3, 2, 2, 2), p(2, 2, 3, 2)];
    let below = [p(2, -2, 2, 2), p(3, -2, 2, 2), p(2, -2, 3, 2)];
    let positions = vec![
        p(0, 0, 0, 1),
        p(4, 0, 0, 1),
        p(0, 0, 4, 1),
        above[0],
        above[1],
        above[2],
    ];
    let mut cloth = Cloth::from_mesh(positions, vec![[0, 1, 2], [3, 4, 5]], Fix128::ONE);
    for i in 0..6 {
        cloth.pin(i);
    }
    let start = cloth.positions.clone();
    for (k, &to) in below.iter().enumerate() {
        cloth
            .move_pin(3 + k, to)
            .expect("a pinned particle in range");
    }
    cloth.step(Fix128::from_ratio(1, 60));
    assert_eq!(
        &cloth.positions[3..6],
        &below[..],
        "the pins reach their targets"
    );
    assert_eq!(cloth.remaining_self_contact_crossings(&start), 3);
}

#[test]
fn a_pinned_triangle_moved_edge_first_across_a_pinned_triangle_counts_each_edge_pair_once() {
    // Two separate triangles, every particle pinned. A = [0, 1, 2] lies in y = 0 with legs
    // of length 4 along x and z. B = [3, 4, 5] lies in the plane z = 1 with P = (x0, -1, 1),
    // Q = (x0, 1, 1), R = (x0 - 3, 2, 1); in one step `move_pin` carries B along x from
    // x0 = -1 to x0 = 6. Closed form, with x0(t) = -1 + 7t:
    // - no vertex-face event: B's vertices stay at y = -1, 1, 2 (never on A's plane) and
    //   A's vertices stay at z = 0, 0, 4 (never on B's plane);
    // - B meets y = 0 on x in [x0 - 1, x0] (edge PQ at x0, edge RP at x0 - 1; QR keeps
    //   y >= 1), and A meets z = 1 on x in [0, 3], bounded by edge 0-2 (x = 0) and edge
    //   1-2 (x + z = 4, so x = 3);
    // - so PQ crosses edge 0-2 at t = 1/7 and edge 1-2 at t = 4/7, RP crosses edge 0-2 at
    //   t = 2/7 and edge 1-2 at t = 5/7: four edge-pair events, each once;
    // - no B edge is parallel to an A edge, and the start ([-2, -1]) and end ([5, 6])
    //   overlaps along y = 0, z = 1 miss [0, 3], so neither pose intersects.
    // The count is 4 from the frame's edge-pair events alone. The continuous test behind
    // the repair skips pairs whose four particles are all pinned, so this count must not
    // depend on it.
    let p = |x: i64, y: i64, z: i64| Vec3Fix::from_int(x, y, z);
    let b_at = |x0: i64| [p(x0, -1, 1), p(x0, 1, 1), p(x0 - 3, 2, 1)];
    let (start_b, end_b) = (b_at(-1), b_at(6));
    let mut positions = vec![p(0, 0, 0), p(4, 0, 0), p(0, 0, 4)];
    positions.extend_from_slice(&start_b);
    let mut cloth = Cloth::from_mesh(positions, vec![[0, 1, 2], [3, 4, 5]], Fix128::ONE);
    for i in 0..6 {
        cloth.pin(i);
    }
    let start = cloth.positions.clone();
    for (k, &to) in end_b.iter().enumerate() {
        cloth
            .move_pin(3 + k, to)
            .expect("a pinned particle in range");
    }
    cloth.step(Fix128::from_ratio(1, 60));
    assert_eq!(
        &cloth.positions[3..6],
        &end_b[..],
        "the pins reach their targets"
    );
    assert_eq!(cloth.remaining_self_contact_crossings(&start), 4);
}
