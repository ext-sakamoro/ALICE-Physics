//! Layout of [`Fluid::box_boundary`] for boxes whose sides are not whole multiples of the
//! spacing in `Fix128`.
//!
//! The box is open at the top, so the boundary has five faces: the floor and four walls.
//! Each face is lined with `layers` shells. Shell `m` (counted outwards from 0) lies at a
//! distance of `(m + 1/2) s` outside its face, on every face and for any box. Fluid placed
//! flush against a face (first row `s/2` inside it) then continues the boundary lattice with
//! a gap of exactly `s`.
//!
//! The truth is the face planes and hand-written cell counts, not the generator's index.
//! - Every point is read back through `to_f64`, and the distinct coordinate values along each
//!   axis are sorted, each with its number of points.
//! - On each side that has a face, the outermost `layers` values are the shells. Each must lie
//!   at `(m + 1/2) s` from its face plane and hold the closed-form number of points. That count
//!   comes from the hand-written cells of the other two axes.
//! - Every other value is the inner lattice. There must be exactly the hand-written number of
//!   cells of them, strictly between the faces.
//! - No point lies strictly inside the box, and none lies at or above `max.y` (no lid).
//! - An axis with no compared values fails.
//!
//! A corner or edge point is checked on every axis where it is a shell, because each axis's
//! values carry their own counts. A layout that moved only the corner columns would leave a
//! face's shell short of its count.
//!
//! The cells per axis are the nearest whole number of spacings, with a tie taking the lower
//! one. Each case prints the remainder `r/s` and the step from the last inner value to the
//! first shell (`seam/s`, in `(1/2, 3/2]`; 1 when the side is whole).

use alice_physics_core::fluid::Fluid;
use alice_physics_core::math::{Fix128, Vec3Fix};

/// One face's shells: (face name, (distance from the face, points) per shell, seam to the
/// inner lattice).
type FaceShells<'a> = (&'a str, Vec<(f64, usize)>, f64);

const LAYERS: usize = 2;
/// Distance tolerance (m). Coordinates stay within |c| <= 3.3 m. `to_f64` rounds a value
/// there to within ulp/2 <= 4.4e-16 m. The point and the face plane give two such errors,
/// and the f64 subtraction gives one more: 1.3e-15 m. TOL is 4 ulp(4) = 3.6e-15 m. That is far
/// below the s/2 that separates the tie and overshoot cases from their neighbours. It is above
/// a one-unit (2^-64 m) move, which this test does not claim to see.
const TOL: f64 = 3.6e-15;
/// One raw unit of `Fix128` (2^-64)
const U: Fix128 = Fix128::from_raw(0, 1);

fn fx(v: f64) -> Fix128 {
    Fix128::from_f64(v)
}

/// The dam-break spacing at `n` layers over 0.55 m.
fn spacing(n: i64) -> Fix128 {
    fx(0.55) / Fix128::from_int(n)
}

struct Case {
    name: &'static str,
    min: Vec3Fix,
    max: Vec3Fix,
    s: Fix128,
    /// cells per axis, written by hand from the side lengths
    cells: [i64; 3],
}

/// Strictly between the two faces, compared in `Fix128`: a value one raw unit inside a face
/// is inside, a value on the face is not (an `f64` read cannot tell these apart).
fn within(v: Fix128, lo: Fix128, hi: Fix128) -> bool {
    v > lo && v < hi
}

/// The coordinate of `p` on `axis`.
fn coord(p: &Vec3Fix, axis: usize) -> Fix128 {
    [p.x, p.y, p.z][axis]
}

fn distinct_sorted(mut v: Vec<f64>) -> Vec<(f64, usize)> {
    v.sort_by(f64::total_cmp);
    let mut out: Vec<(f64, usize)> = Vec::new();
    for x in v {
        match out.last_mut() {
            Some((last, count)) if (x - *last).abs() <= TOL => *count += 1,
            _ => out.push((x, 1)),
        }
    }
    out
}

fn check(c: &Case) {
    let sf = c.s.to_f64();
    let pts = Fluid::box_boundary(c.min, c.max, c.s, LAYERS);
    let lo = [c.min.x.to_f64(), c.min.y.to_f64(), c.min.z.to_f64()];
    let hi = [c.max.x.to_f64(), c.max.y.to_f64(), c.max.z.to_f64()];
    let l = LAYERS as i64;
    // lattice extent across one shell of a face normal to `axis`: x and z span their cells
    // and both shell sets, y spans its cells and the floor shells (no lid)
    let span = |a: usize| {
        if a == 1 {
            c.cells[1] + l
        } else {
            c.cells[a] + 2 * l
        }
    };
    let shell_count = |axis: usize| -> usize {
        (0..3).filter(|&a| a != axis).map(span).product::<i64>() as usize
    };
    let mut failures: Vec<String> = Vec::new();
    let mut compared = 0;
    for axis in 0..3 {
        let values = distinct_sorted(
            pts.iter()
                .map(|p| [p.x.to_f64(), p.y.to_f64(), p.z.to_f64()][axis])
                .collect(),
        );
        compared += values.len();
        let r_over_s = ((hi[axis] - lo[axis]) - c.cells[axis] as f64 * sf) / sf;
        let mut sides: Vec<FaceShells> = Vec::new();
        // shells below min: outermost first in `values`, so the innermost is the last of them
        let below: Vec<(f64, usize)> = values.iter().take(LAYERS).rev().copied().collect();
        sides.push((
            ["-x", "floor", "-z"][axis],
            below
                .iter()
                .map(|&(v, k)| ((lo[axis] - v) / sf, k))
                .collect(),
            0.0,
        ));
        let mut inner = &values[LAYERS.min(values.len())..];
        if axis != 1 && values.len() >= 2 * LAYERS {
            let k = values.len() - LAYERS;
            let above: Vec<(f64, usize)> = values[k..]
                .iter()
                .map(|&(v, n)| ((v - hi[axis]) / sf, n))
                .collect();
            let seam = inner[..k - LAYERS]
                .last()
                .map_or(f64::NAN, |&(v, _)| (values[k].0 - v) / sf);
            sides.push((["+x", "", "+z"][axis], above, seam));
            inner = &values[LAYERS..k];
        }
        for (face, shells, seam) in &sides {
            let d: Vec<f64> = shells.iter().map(|&(d, _)| d).collect();
            let n: Vec<usize> = shells.iter().map(|&(_, n)| n).collect();
            println!(
                "{} face {face:>5}: r/s {r_over_s:+.6}, shells at {d:?} s (want 0.5, 1.5), gap {:.6} s, seam {seam:.6} s, points {n:?} (want {})",
                c.name,
                0.5 + d.first().copied().unwrap_or(f64::NAN),
                shell_count(axis)
            );
            if shells.len() != LAYERS {
                failures.push(format!(
                    "face {face}: {} shells, want {LAYERS}",
                    shells.len()
                ));
            }
            for (m, &(dist, count)) in shells.iter().enumerate() {
                if ((dist - (m as f64 + 0.5)) * sf).abs() > TOL {
                    failures.push(format!("face {face} shell {m} at {dist} s"));
                }
                if count != shell_count(axis) {
                    failures.push(format!(
                        "face {face} shell {m} holds {count} points, want {}",
                        shell_count(axis)
                    ));
                }
            }
        }
        if inner.len() as i64 != c.cells[axis] {
            failures.push(format!(
                "axis {axis}: {} inner values, want {} cells",
                inner.len(),
                c.cells[axis]
            ));
        }
        // the inner lattice, counted exactly: the distinct values strictly between the faces
        // (in Fix128) are the cells, and every other value is a shell
        let (lo_f, hi_f) = (coord(&c.min, axis), coord(&c.max, axis));
        let mut exact: Vec<Fix128> = pts.iter().map(|p| coord(p, axis)).collect();
        exact.sort();
        exact.dedup();
        let between = exact.iter().filter(|&&v| within(v, lo_f, hi_f)).count();
        let shells_here = if axis == 1 { LAYERS } else { 2 * LAYERS };
        if between as i64 != c.cells[axis] || exact.len() != between + shells_here {
            failures.push(format!(
                "axis {axis}: {between} values strictly between the faces (want {}), {} beyond them (want {shells_here})",
                c.cells[axis],
                exact.len() - between
            ));
        }
    }
    // no point strictly inside the open-top box, and none at or above its top, both in Fix128
    let inside = pts
        .iter()
        .filter(|p| within(p.x, c.min.x, c.max.x) && p.y > c.min.y && within(p.z, c.min.z, c.max.z))
        .count();
    let lid = pts.iter().filter(|p| p.y >= c.max.y).count();
    println!("{}: {} points, {compared} values compared, inside the box {inside}, at or above max.y {lid}", c.name, pts.len());
    assert!(compared > 0, "{}: no coordinate values compared", c.name);
    if inside != 0 {
        failures.push(format!("{inside} points inside the box"));
    }
    if lid != 0 {
        failures.push(format!("{lid} points at or above max.y"));
    }
    assert!(failures.is_empty(), "{}: {failures:#?}", c.name);
}

fn tank(n: i64, width: f64, cells: [i64; 3]) -> Case {
    let two = Fix128::from_int(2);
    let (len, w) = (fx(3.22), fx(width));
    Case {
        name: "tank",
        min: Vec3Fix::new(-len / two, Fix128::ZERO, -w / two),
        max: Vec3Fix::new(len / two, Fix128::ONE, w / two),
        s: spacing(n),
        cells,
    }
}

/// A box from the origin with sides `k_i s + extra_i`.
fn unit_box(
    name: &'static str,
    s: Fix128,
    k: [i64; 3],
    extra: [Fix128; 3],
    cells: [i64; 3],
) -> Case {
    let side = |i: usize| Fix128::from_int(k[i]) * s + extra[i];
    Case {
        name,
        min: Vec3Fix::ZERO,
        max: Vec3Fix::new(side(0), side(1), side(2)),
        s,
        cells,
    }
}

/// The dam-break tank (3.22 × 1 × 1 m): x is 64.4 spacings at n = 11 (64 cells) and
/// 128.8 at n = 22 (129 cells, the lattice overshoots by 0.2 s). The 1 m sides are 20 and 40
/// spacings by intent, but the spacing from f64 0.55 is a few units high, so they are a few
/// units short of them. They still count 20 and 40.
#[test]
fn every_face_of_the_dam_break_tank_has_its_shells_half_a_spacing_out() {
    check(&tank(11, 1.0, [64, 20, 20]));
    check(&tank(22, 1.0, [129, 40, 40]));
}

/// The same tank 1.03 m wide: z is 20.6 spacings at n = 11 (21 cells) and 41.2 at n = 22
/// (41 cells).
#[test]
fn both_max_side_walls_of_a_wider_tank_have_their_shells_half_a_spacing_out() {
    check(&tank(11, 1.03, [64, 20, 21]));
    check(&tank(22, 1.03, [129, 40, 41]));
}

/// Sides one raw unit short of 8 and 6 spacings: the count that fits loses a cell, the nearest
/// count keeps 8 and 6 (r = -1 unit).
#[test]
fn sides_one_unit_short_of_whole_keep_their_cells() {
    let s = spacing(11);
    check(&unit_box(
        "one unit short",
        s,
        [8, 12, 6],
        [-U, Fix128::ZERO, -U],
        [8, 12, 6],
    ));
}

/// Sides half a spacing plus one unit short of whole: the nearest count is the whole number,
/// and the inner lattice overshoots the face by s/2 - 1 unit with no point inside the box.
/// Run at two odd spacings and an even one (in raw units of 2^-64): the last inner value is
/// pinned to the unit on all three, so a change in either rounding of the layout turns one of
/// them red. With s odd the last inner value is an exact tie: at the first odd spacing it
/// rounds down to even, at the second it rounds up, so a product that drops the bits below a
/// unit (truncates) instead of rounding them to even moves the second one and nothing else.
///
/// Expected values, worked in plain integers on the raw units (min = 0, so a coordinate is its
/// raw value; every value is under 2^64). For an axis of k cells:
/// side = k s + 1 - h with h = trunc(s / 2), last inner value = (k - 1/2) s = (2k - 1) s / 2
/// rounded half to even. The asserted axes are x (k = 8) and z (k = 6); y (k = 12, no extra)
/// is not asserted here.
/// - odd: 0.55 as f64 is 10145709240540254208 / 2^64 exactly; / 11 = 922337203685477655.27...,
///   so s = 922337203685477655, h = 461168601842738827.
///   x: side 6917529027641082414, last 6917529027641082412 (2 units inside).
///   z: side 5072854620270127104, last 5072854620270127102 (2 units inside).
///   Both ties round down: 15 s = 2 * 6917529027641082412 + 1 and 11 s =
///   2 * 5072854620270127102 + 1, each floor already even.
/// - odd, tie up: s = 922337203685477653 (two units less), h = 461168601842738826.
///   x: side 6917529027641082399, last 6917529027641082398 (1 unit inside; 15 s =
///   2 * 6917529027641082397 + 1, the floor is odd, so the tie rounds up).
///   z: side 5072854620270127093, last 5072854620270127092 (1 unit inside; 11 s =
///   2 * 5072854620270127091 + 1, rounds up).
/// - even: s = h + h = 922337203685477654.
///   x: side 6917529027641082406, last 6917529027641082405 (1 unit inside).
///   z: side 5072854620270127098, last 5072854620270127097 (1 unit inside).
#[test]
fn an_overshoot_just_under_half_a_spacing_keeps_the_box_empty() {
    const K: [i64; 3] = [8, 12, 6];
    let raw = |v: u64| Fix128::from_raw(0, v);
    let odd = spacing(11);
    let h = odd / Fix128::from_int(2);
    // (name, s, [(axis, k, side, last inner value)]), raw literals from the derivation above
    let cases = [
        (
            "overshoot, odd s",
            raw(922_337_203_685_477_655),
            [
                (
                    0,
                    8,
                    raw(6_917_529_027_641_082_414),
                    raw(6_917_529_027_641_082_412),
                ),
                (
                    2,
                    6,
                    raw(5_072_854_620_270_127_104),
                    raw(5_072_854_620_270_127_102),
                ),
            ],
        ),
        (
            "overshoot, odd s, tie rounds up",
            raw(922_337_203_685_477_653),
            [
                (
                    0,
                    8,
                    raw(6_917_529_027_641_082_399),
                    raw(6_917_529_027_641_082_398),
                ),
                (
                    2,
                    6,
                    raw(5_072_854_620_270_127_093),
                    raw(5_072_854_620_270_127_092),
                ),
            ],
        ),
        (
            "overshoot, even s",
            raw(922_337_203_685_477_654),
            [
                (
                    0,
                    8,
                    raw(6_917_529_027_641_082_406),
                    raw(6_917_529_027_641_082_405),
                ),
                (
                    2,
                    6,
                    raw(5_072_854_620_270_127_098),
                    raw(5_072_854_620_270_127_097),
                ),
            ],
        ),
    ];
    // the inputs the test builds are the ones the derivation starts from
    assert_eq!(odd, cases[0].1, "odd spacing");
    assert_eq!(odd - U - U, cases[1].1, "odd spacing, tie up");
    assert_eq!(h + h, cases[2].1, "even spacing");
    for (name, s, rows) in cases {
        let half = s / Fix128::from_int(2);
        let case = unit_box(name, s, K, [U - half, Fix128::ZERO, U - half], [8, 12, 6]);
        check(&case);
        let pts = Fluid::box_boundary(case.min, case.max, s, LAYERS);
        for (axis, k, side, last) in rows {
            // the table row belongs to the case's own cell count on that axis
            assert_eq!(K[axis], k, "{name}, axis {axis}: k of the table row");
            assert_eq!(coord(&case.max, axis), side, "{name}, axis {axis}: side");
            let last_inner = pts
                .iter()
                .map(|p| coord(p, axis))
                .filter(|&v| v < side)
                .max();
            assert_eq!(
                last_inner,
                Some(last),
                "{name}, axis {axis}: last inner value"
            );
        }
    }
}

/// The exact comparison the layout test uses: one raw unit inside a face is inside, the
/// face itself is not, on both faces.
#[test]
fn within_counts_one_unit_inside_and_not_the_face() {
    let (lo, hi) = (Fix128::ZERO, Fix128::ONE);
    assert!(within(hi - U, lo, hi), "hi - U is inside");
    assert!(!within(hi, lo, hi), "hi is outside");
    assert!(within(lo + U, lo, hi), "lo + U is inside");
    assert!(!within(lo, lo, hi), "lo is outside");
    // the f64 read the test no longer uses for this cannot tell hi - U from hi
    assert_eq!((hi - U).to_f64(), hi.to_f64());
}

/// Sides exactly half a spacing over a whole number take the lower count (the tie rule).
/// The spacing is made even in raw units so that half of it is exact.
#[test]
fn a_side_exactly_half_a_spacing_over_takes_the_lower_count() {
    let h = spacing(11) / Fix128::from_int(2);
    let s = h + h;
    check(&unit_box(
        "tie",
        s,
        [8, 12, 6],
        [h, Fix128::ZERO, h],
        [8, 12, 6],
    ));
}

/// A box of whole spacings is the case the layout has always handled.
#[test]
fn a_box_of_whole_spacings_keeps_its_layout() {
    let s = spacing(11);
    check(&unit_box(
        "whole",
        s,
        [8, 12, 6],
        [Fix128::ZERO; 3],
        [8, 12, 6],
    ));
}

/// The nearest count is the one shared with a fluid lattice that fills the box.
#[test]
fn lattice_cells_is_the_nearest_count_with_ties_down() {
    let s = spacing(11);
    let h = (s / Fix128::from_int(2)) + (s / Fix128::from_int(2));
    let half = s / Fix128::from_int(2);
    let at = |len: Fix128, sp: Fix128| Fluid::lattice_cells(Fix128::ZERO, len, sp);
    assert_eq!(
        at(Fix128::from_int(20) * s - U, s),
        20,
        "one unit short of 20"
    );
    assert_eq!(at(Fix128::from_int(20) * s, s), 20, "exactly 20");
    assert_eq!(
        at(Fix128::from_int(20) * s + half - U, s),
        20,
        "just under half over"
    );
    assert_eq!(
        at(Fix128::from_int(20) * h + h / Fix128::from_int(2), h),
        20,
        "exactly half over: lower"
    );
    assert_eq!(
        at(Fix128::from_int(20) * s + half + U, s),
        21,
        "just over half over"
    );
    assert_eq!(at(fx(3.22), s), 64, "64.4 spacings");
    assert_eq!(at(Fix128::ZERO, s), 0, "empty side");
    assert_eq!(at(Fix128::ONE, Fix128::ZERO), 0, "no spacing");
    assert_eq!(
        Fluid::lattice_cells(Fix128::ONE, Fix128::ZERO, s),
        0,
        "inverted side"
    );
}

/// `Fluid::box_boundary_count` is the closed form of what `Fluid::box_boundary` lays: equal
/// for every box of 1 to 6 cells a side (whole and not whole numbers of spacings), 1 to 3
/// layers, and the empty cases; `None` past the limit, `Some` at it.
#[test]
fn the_boundary_count_is_the_closed_form_of_the_laying() {
    let s = Fix128::from_ratio(1, 10);
    let mut compared = 0usize;
    for (nx, ny, nz) in [(1, 1, 1), (2, 3, 4), (6, 1, 5), (3, 6, 2), (5, 5, 5)] {
        for extra in [0, 3] {
            let side = |n: i64| Fix128::from_ratio(10 * n + extra, 100);
            let max = Vec3Fix::new(side(nx), side(ny), side(nz));
            for layers in 1..=3 {
                let laid = Fluid::box_boundary(Vec3Fix::ZERO, max, s, layers).len();
                assert_eq!(
                    Fluid::box_boundary_count(Vec3Fix::ZERO, max, s, layers, usize::MAX),
                    Some(laid),
                    "{nx} {ny} {nz} +{extra} layers {layers}"
                );
                assert_eq!(
                    Fluid::box_boundary_count(Vec3Fix::ZERO, max, s, layers, laid),
                    Some(laid)
                );
                assert_eq!(
                    Fluid::box_boundary_count(Vec3Fix::ZERO, max, s, layers, laid - 1),
                    None
                );
                compared += 1;
            }
        }
    }
    assert_eq!(compared, 30);
    let one = Vec3Fix::new(Fix128::ONE, Fix128::ONE, Fix128::ONE);
    assert_eq!(
        Fluid::box_boundary_count(Vec3Fix::ZERO, one, s, 0, 0),
        Some(0)
    );
    assert_eq!(
        Fluid::box_boundary_count(Vec3Fix::ZERO, one, Fix128::ZERO, 2, 0),
        Some(0)
    );
    assert_eq!(
        Fluid::box_boundary_count(one, Vec3Fix::ZERO, s, 2, 0),
        Some(0)
    );
}
