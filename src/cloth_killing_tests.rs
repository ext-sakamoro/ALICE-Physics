//! The self-contact's small exact parts against closed forms: the halving budget's rule,
//! the rest-shape distances (point–segment, point–triangle, segment–segment, each with
//! the case its formula clamps or rejects), and the crossing grid's cell of a coordinate
//! and cells of a range. Every point is on a grid of halves, so each squared distance is
//! exact in the fixed point and compared with `==`.

#![cfg(test)]

use super::{
    point_segment_distance_sq, requests_more_than_the_budget_delivers,
    rest_point_triangle_distance_sq, rest_segment_distance_sq, CrossingGrid, Fix128, Vec3Fix,
    MAX_MOVE_PER_GAP,
};

fn int(v: i64) -> Fix128 {
    Fix128::from_int(v)
}

/// a point of halves: (x/2, y/2, z/2)
fn h(x: i64, y: i64, z: i64) -> Vec3Fix {
    Vec3Fix::new(
        Fix128::from_ratio(x, 2),
        Fix128::from_ratio(y, 2),
        Fix128::from_ratio(z, 2),
    )
}

#[test]
fn the_budget_skips_a_move_of_more_than_sixteen_gaps() {
    // oracle: CORRECTION_TRIALS = 5 halvings bring a move down by 2⁴ = 16, so a contact
    // asking reach / denom > 16 gaps is skipped and one asking exactly 16 is kept
    assert_eq!(MAX_MOVE_PER_GAP, 16);
    assert!(requests_more_than_the_budget_delivers(int(17), int(1)));
    assert!(!requests_more_than_the_budget_delivers(int(16), int(1)));
    assert!(!requests_more_than_the_budget_delivers(int(1), int(1)));
    assert!(requests_more_than_the_budget_delivers(int(33), int(2)));
    assert!(!requests_more_than_the_budget_delivers(int(32), int(2)));
}

#[test]
fn point_to_segment_is_the_distance_to_its_nearest_point() {
    // oracle: segment (1,0,0)–(3,0,0); (2,1,0) is above its middle (1), (5,1,0) past its
    // end (2² + 1 = 5), (−1,2,0) before its start (2² + 2² = 8)
    let (a, b) = (h(2, 0, 0), h(6, 0, 0));
    assert_eq!(point_segment_distance_sq(h(4, 2, 0), a, b), int(1));
    assert_eq!(point_segment_distance_sq(h(10, 2, 0), a, b), int(5));
    assert_eq!(point_segment_distance_sq(h(-2, 4, 0), a, b), int(8));
    // a zero-length segment is its point: (1,0,0) to itself is 0, (1,2,0) to it is 4
    assert_eq!(point_segment_distance_sq(a, a, a), Fix128::ZERO);
    assert_eq!(point_segment_distance_sq(h(2, 4, 0), a, a), int(4));
}

#[test]
fn point_to_triangle_is_the_height_over_its_inside() {
    // oracle: triangle (1,1,0) (3,1,0) (1,3,0); (1.5,1.5,1) is 1 above a point inside it
    let (a, b, c) = (h(2, 2, 0), h(6, 2, 0), h(2, 6, 0));
    assert_eq!(rest_point_triangle_distance_sq(h(3, 3, 2), a, b, c), int(1));
    // a triangle of zero area (three points on a line) is measured as its edges: the line
    // y = 1 from x = 1 to 3, the point (2,3,0) is 2 from it
    let d = h(4, 2, 0);
    assert_eq!(rest_point_triangle_distance_sq(h(4, 6, 0), a, d, b), int(4));
}

#[test]
fn segment_to_segment_is_the_distance_of_their_nearest_points() {
    // oracle: (1,2,0)–(3,2,0) and (2,1,1)–(2,3,1) cross 1 apart at their middles
    assert_eq!(
        rest_segment_distance_sq(h(2, 4, 0), h(6, 4, 0), h(4, 2, 2), h(4, 6, 2)),
        int(1)
    );
    // skew and not at the middles: (0,0,0)–(4,0,0) and (1,−1,2)–(1,3,2) are 2 apart at
    // s = 1/4, t = 1/4
    assert_eq!(
        rest_segment_distance_sq(h(0, 0, 0), h(8, 0, 0), h(2, -2, 4), h(2, 6, 4)),
        int(4)
    );
    // parallel: (0,0,0)–(2,0,0) and (3,1,0)–(5,1,0), the nearest are the ends (2,0,0) and
    // (3,1,0), 1² + 1² = 2
    assert_eq!(
        rest_segment_distance_sq(h(0, 0, 0), h(4, 0, 0), h(6, 2, 0), h(10, 2, 0)),
        int(2)
    );
}

/// A grid of cell 1 over points from (−4,−4,−4) to (4,4,4)
fn grid() -> CrossingGrid {
    let pos = [h(-8, -8, -8), h(8, 8, 8)];
    CrossingGrid::new(&pos, &[], &[[0, 1]], Fix128::ONE)
}

#[test]
fn the_cell_of_a_coordinate_counts_cells_from_the_origin() {
    // oracle: floor((x − o) / cell), clamped to [0, dim − 1]; with the edge's box as the
    // cell side (8) and the origin −4, the coordinate −1 is in cell 0, and with a cell of 1
    // it is in cell 3 (counted from a negative origin)
    let mut g = grid();
    let o = Fix128::from_int(-4);
    g.cell = Fix128::ONE;
    g.inv_cell = Fix128::ONE;
    assert_eq!(g.axis(Fix128::from_int(-1), o, 8), 3);
    assert_eq!(g.axis(Fix128::from_ratio(-1, 2), o, 8), 3);
    assert_eq!(g.axis(Fix128::from_int(-5), o, 8), 0);
    assert_eq!(g.axis(Fix128::from_int(10), o, 8), 7);
    // cell 4: one ulp below the far end (4·3 from the origin) is still the last cell, 2,
    // though (12 − ulp) · ¼ rounds to 3
    g.cell = Fix128::from_int(4);
    g.inv_cell = Fix128::from_ratio(1, 4);
    let ulp = Fix128::from_raw(0, 1);
    let near_end = o + Fix128::from_int(12) - ulp;
    assert_eq!(g.axis(near_end, o, 3), 2);
}

#[test]
fn the_cells_of_a_range_are_every_cell_in_it_once() {
    // oracle: x + dx (y + dy z) over the box of cells; a grid of one cell has the one cell 0
    let one = CrossingGrid::new(&[h(0, 0, 0), h(1, 1, 1)], &[], &[[0, 1]], Fix128::ONE);
    assert_eq!(one.dim, [1, 1, 1]);
    assert_eq!(one.cells_of([0; 6]).collect::<Vec<_>>(), [0]);
    let mut g = grid();
    g.dim = [2, 3, 2];
    let all: Vec<u64> = g.cells_of([0, 0, 0, 1, 2, 1]).collect();
    assert_eq!(all, (0..12).collect::<Vec<u64>>());
    assert_eq!(g.cells_of([1, 1, 1, 1, 2, 1]).collect::<Vec<_>>(), [9, 11]);
}
