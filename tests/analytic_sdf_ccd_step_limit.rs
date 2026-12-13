//! Oracles for marching a field with walls (`SdfField::step_limit` / `wall_clearance`).
//!
//! The field: space cut into unit cells by the integer planes (the walls). A cell holds
//! either a sphere lying inside it with at least `CLEAR` to every wall, or nothing. The
//! field in a cell is the distance to that cell's own sphere only (`0.5` in an empty
//! cell), so it is 1-Lipschitz inside a cell and jumps at the walls: near a wall it
//! overstates the distance to the next cell's sphere, and a march that steps by the
//! field alone can step over it.
//!
//! oracle: the truth is the zero set of that piecewise field, computed in f64
//! independently of the march: the ray is walked cell by cell (the integer planes it
//! crosses), and in each cell the first root of `|o + t d − c|² = ρ²` inside the cell's
//! interval is taken (the spheres lie inside their cells, so the piece is the whole
//! sphere). A ray whose segment comes within the tolerance of a piece without a root is
//! a graze: either answer is right there. The sphere-trace truth is the first `t` with
//! `|x(t) − c| ≤ ρ + r` over all spheres (closed form per sphere).

#![cfg(feature = "std")]

use alice_physics_core::math::{Fix128, QuatFix, Vec3Fix};
use alice_physics_core::sdf_ccd::{ray_march_sdf, sphere_trace_sdf_field, SdfCcdConfig};
use alice_physics_core::sdf_collider::{
    SdfCollider, SdfField, SdfFrame, SdfUnion, WalledFieldRefusal,
};
use alice_physics_core::sim_modifier::ModifiedSdf;

/// Clearance of every sphere from the walls of its cell.
const CLEAR: f32 = 0.05;
/// How far a step goes past the wall it ends at, measured across that wall: above the
/// position error of the march at the largest coordinates used here (|p| < 32, f32
/// spacing 3.8e-6) and below `CLEAR`.
const PAST: f32 = 1e-3;
/// Cells with |index| up to this hold spheres; farther cells are empty.
const SPAN: i32 = 4;

/// The sphere of cell `(i, j, k)`, if it holds one: centre and radius, in f64.
fn piece(i: i32, j: i32, k: i32) -> Option<([f64; 3], f64)> {
    if i.abs() > SPAN || j.abs() > SPAN || k.abs() > SPAN {
        return None;
    }
    let mut h = (i as i64 * 73_856_093) ^ (j as i64 * 19_349_663) ^ (k as i64 * 83_492_791);
    let mut next = || {
        h = h
            .wrapping_mul(6_364_136_223_846_793_005)
            .wrapping_add(1_442_695_040_888_963_407);
        ((h >> 33) as u32) as f64 / u32::MAX as f64
    };
    if next() < 0.4 {
        return None;
    }
    // small spheres are the ones a field-only step skips
    let rho = 0.02 + 0.18 * next() * next();
    let room = 0.5 - f64::from(CLEAR) - rho;
    let c = [
        f64::from(i) + 0.5 + room * (2.0 * next() - 1.0),
        f64::from(j) + 0.5 + room * (2.0 * next() - 1.0),
        f64::from(k) + 0.5 + room * (2.0 * next() - 1.0),
    ];
    Some((c, rho))
}

/// The piecewise field, with or without declaring its walls.
struct Cells {
    walls: bool,
}

impl Cells {
    fn eval(x: f32, y: f32, z: f32) -> (f32, (f32, f32, f32)) {
        let cell = (x.floor() as i32, y.floor() as i32, z.floor() as i32);
        match piece(cell.0, cell.1, cell.2) {
            None => (0.5, (0.0, 1.0, 0.0)),
            Some((c, rho)) => {
                let d = [x - c[0] as f32, y - c[1] as f32, z - c[2] as f32];
                let l = (d[0] * d[0] + d[1] * d[1] + d[2] * d[2]).sqrt();
                let n = if l > 0.0 {
                    (d[0] / l, d[1] / l, d[2] / l)
                } else {
                    (0.0, 1.0, 0.0)
                };
                (l - rho as f32, n)
            }
        }
    }
}

impl SdfField for Cells {
    fn distance(&self, x: f32, y: f32, z: f32) -> f32 {
        Self::eval(x, y, z).0
    }

    fn normal(&self, x: f32, y: f32, z: f32) -> (f32, f32, f32) {
        Self::eval(x, y, z).1
    }

    fn step_limit(&self, x: f32, y: f32, z: f32, dx: f32, dy: f32, dz: f32) -> f32 {
        if !self.walls {
            return f32::INFINITY;
        }
        // per axis: to the next wall along the ray, then `PAST` across it
        let mut lim = f32::INFINITY;
        for (p, a) in [(x, dx), (y, dy), (z, dz)] {
            let w = if a > 0.0 {
                (p.floor() + 1.0 - p) / a
            } else if a < 0.0 {
                (p.ceil() - 1.0 - p) / a
            } else {
                continue;
            };
            lim = lim.min(w + PAST / a.abs());
        }
        lim
    }

    fn wall_clearance(&self) -> f32 {
        if self.walls {
            CLEAR
        } else {
            f32::INFINITY
        }
    }
}

/// The truth for a ray: `Some(t)` at the first root, `None` with the least field value.
fn ray_truth(o: [f64; 3], d: [f64; 3], tmax: f64) -> (Option<f64>, f64) {
    let mut t = 0.0;
    let mut least = f64::INFINITY;
    let mut cell = [o[0].floor(), o[1].floor(), o[2].floor()];
    while t < tmax {
        // where the ray leaves this cell
        let mut t1 = tmax;
        let mut axis = 3;
        for a in 0..3 {
            let wall = if d[a] > 0.0 {
                cell[a] + 1.0
            } else if d[a] < 0.0 {
                cell[a]
            } else {
                continue;
            };
            let ta = (wall - o[a]) / d[a];
            if ta < t1 {
                t1 = ta;
                axis = a;
            }
        }
        match piece(cell[0] as i32, cell[1] as i32, cell[2] as i32) {
            None => least = least.min(0.5),
            Some((c, rho)) => {
                let oc = [o[0] - c[0], o[1] - c[1], o[2] - c[2]];
                let b = oc[0] * d[0] + oc[1] * d[1] + oc[2] * d[2];
                let cc = oc[0] * oc[0] + oc[1] * oc[1] + oc[2] * oc[2] - rho * rho;
                let disc = b * b - cc;
                if disc >= 0.0 {
                    let root = -b - disc.sqrt();
                    if root >= t && root <= t1 {
                        return (Some(root), least);
                    }
                }
                // least distance to the sphere over this cell's interval
                let tc = (-b).clamp(t, t1);
                let q = [oc[0] + tc * d[0], oc[1] + tc * d[1], oc[2] + tc * d[2]];
                least = least.min((q[0] * q[0] + q[1] * q[1] + q[2] * q[2]).sqrt() - rho);
            }
        }
        if axis == 3 {
            break;
        }
        cell[axis] += d[axis].signum();
        t = t1;
    }
    (None, least)
}

fn lcg(s: &mut u64) -> f64 {
    *s = s
        .wrapping_mul(6_364_136_223_846_793_005)
        .wrapping_add(1_442_695_040_888_963_407);
    ((*s >> 33) as u32) as f64 / u32::MAX as f64
}

/// Rays from a sphere of radius 7 towards points inside the populated block.
fn rays(n: usize) -> Vec<([f64; 3], [f64; 3])> {
    let mut s = 0x5eed_u64;
    (0..n)
        .map(|_| {
            // a direction uniform on the sphere without trig: a point of the unit ball
            // (rejection from the cube), scaled out to radius 7
            let o = loop {
                let w = [
                    2.0 * lcg(&mut s) - 1.0,
                    2.0 * lcg(&mut s) - 1.0,
                    2.0 * lcg(&mut s) - 1.0,
                ];
                let r2 = w[0] * w[0] + w[1] * w[1] + w[2] * w[2];
                if (0.01..=1.0).contains(&r2) {
                    let r = r2.sqrt();
                    break [7.0 * w[0] / r, 7.0 * w[1] / r, 7.0 * w[2] / r];
                }
            };
            let p = [
                4.0 * (2.0 * lcg(&mut s) - 1.0),
                4.0 * (2.0 * lcg(&mut s) - 1.0),
                4.0 * (2.0 * lcg(&mut s) - 1.0),
            ];
            let mut d = [p[0] - o[0], p[1] - o[1], p[2] - o[2]];
            let l = (d[0] * d[0] + d[1] * d[1] + d[2] * d[2]).sqrt();
            d = [d[0] / l, d[1] / l, d[2] / l];
            // f32 inputs: the truth uses exactly the values the march gets
            let o = o.map(|x| f64::from(x as f32));
            let d = d.map(|x| f64::from(x as f32));
            (o, d)
        })
        .collect()
}

#[derive(Debug, Default)]
struct Tally {
    crossings: usize,
    grazes: usize,
    misses: usize,
    stepped_over: usize,
    false_hits: usize,
    late: usize,
}

const TMAX: f64 = 16.0;

fn march_all(walls: bool, max_iterations: usize) -> Tally {
    let col = SdfCollider::new_static(Box::new(Cells { walls }), Vec3Fix::ZERO, QuatFix::IDENTITY)
        .expect("a field without walls or with positive clearance");
    march_placed(&col, QuatFix::IDENTITY, Vec3Fix::ZERO, max_iterations)
}

/// The rays of [`rays`] in the field's own frame, cast in the world through a
/// collider placed at `position` with `rotation`; the truth is in the field's frame.
fn march_placed(
    col: &SdfCollider,
    rotation: QuatFix,
    position: Vec3Fix,
    max_iterations: usize,
) -> Tally {
    let config = SdfCcdConfig {
        max_iterations,
        step_safety: 1.0,
        ..SdfCcdConfig::default()
    };
    let tol = f64::from(config.tolerance);
    let mut tally = Tally::default();
    for (o, d) in rays(5000) {
        let (root, least) = ray_truth(o, d, TMAX);
        let o_world = rotation.rotate_vec(Vec3Fix::from_f32(o[0] as f32, o[1] as f32, o[2] as f32))
            + position;
        let d_world = rotation.rotate_vec(Vec3Fix::from_f32(d[0] as f32, d[1] as f32, d[2] as f32));
        let got = ray_march_sdf(
            o_world,
            d_world,
            Fix128::from_f32(TMAX as f32),
            col,
            &config,
        )
        .expect("the field's clearance is positive");
        match (root, got) {
            (Some(r), Some(hit)) => {
                tally.crossings += 1;
                // the march stops at `distance < tolerance`, before the root
                if hit.t.to_f64() > r + 1e-4 {
                    tally.late += 1;
                }
            }
            (Some(_), None) => {
                tally.crossings += 1;
                tally.stepped_over += 1;
            }
            (None, got) if least < tol => {
                tally.grazes += 1;
                let _ = got;
            }
            (None, Some(_)) => {
                tally.misses += 1;
                tally.false_hits += 1;
            }
            (None, None) => tally.misses += 1,
        }
    }
    tally
}

/// With the walls declared, every crossing of the piecewise field is found, at or
/// before its root, and no ray that stays clear of every piece reports a hit.
#[test]
fn a_march_that_stops_at_walls_finds_every_piece() {
    let t = march_all(true, 1 << 16);
    println!("{t:?}");
    assert!(t.crossings >= 300, "too few crossings to judge: {t:?}");
    assert!(t.misses >= 300, "too few clear rays to judge: {t:?}");
    assert_eq!(t.stepped_over, 0, "{t:?}");
    assert_eq!(t.false_hits, 0, "{t:?}");
    assert_eq!(t.late, 0, "{t:?}");
}

/// A rotated, moved collider: the march turns the ray's direction into the
/// field's frame before asking for the step limit, or it stops at the wrong walls.
#[test]
fn a_placed_and_rotated_field_is_marched_in_its_own_frame() {
    let rotation = QuatFix::from_axis_angle(
        Vec3Fix::from_f32(1.0, 2.0, 3.0).normalize(),
        Fix128::from_f64(0.7),
    );
    let position = Vec3Fix::from_f32(3.0, -2.0, 5.0);
    let col = SdfCollider::new_static(Box::new(Cells { walls: true }), position, rotation)
        .expect("a field without walls or with positive clearance");
    let t = march_placed(&col, rotation, position, 1 << 16);
    println!("{t:?}");
    assert!(t.crossings >= 300, "too few crossings to judge: {t:?}");
    assert_eq!(t.stepped_over, 0, "{t:?}");
    assert_eq!(t.false_hits, 0, "{t:?}");
    assert_eq!(t.late, 0, "{t:?}");
}

/// A union with a field without walls keeps the walls of the walled part: the step
/// stops at the nearer of the parts' limits.
#[test]
fn a_union_keeps_the_walls_of_its_walled_part() {
    struct Far;
    impl SdfField for Far {
        fn distance(&self, x: f32, _y: f32, _z: f32) -> f32 {
            1000.0 - x
        }
        fn normal(&self, _x: f32, _y: f32, _z: f32) -> (f32, f32, f32) {
            (-1.0, 0.0, 0.0)
        }
    }
    let union = SdfUnion::new(Cells { walls: true }, Far);
    assert!(union.walled());
    let col = SdfCollider::new_static(Box::new(union), Vec3Fix::ZERO, QuatFix::IDENTITY)
        .expect("a field without walls or with positive clearance");
    let t = march_placed(&col, QuatFix::IDENTITY, Vec3Fix::ZERO, 1 << 16);
    println!("{t:?}");
    assert!(t.crossings >= 300, "too few crossings to judge: {t:?}");
    assert_eq!(t.stepped_over, 0, "{t:?}");
    assert_eq!(t.late, 0, "{t:?}");
}

/// The same field with its walls undeclared steps over pieces: the test can see the
/// failure it guards against.
#[test]
fn the_same_field_without_walls_is_stepped_over() {
    let t = march_all(false, 1 << 16);
    println!("{t:?}");
    assert!(t.stepped_over >= 1, "{t:?}");
}

/// The wall-limited steps count against `max_iterations`.
///
/// Derivation (from the march loop, before any run): the field is `TOL` in every empty
/// cell, so a distance step is exactly `TOL` long (`TOL < tolerance` is false, no hit),
/// and the limit is `(floor(x) + 1 − x) + PAST` for the +x ray. `TOL = 0.4` does not
/// divide the unit cell, so the limit cuts one step short in every cell:
/// - cell 0, from x = 0.5: limit 0.501 > 0.4 → step 0.4 to 0.9; limit 0.101 < 0.4 →
///   step to 1.001. 2 steps.
/// - cell k (1 ≤ k < K), from k + 0.001: limit 1.0 → step 0.4 to k + 0.401; limit
///   0.6 → step 0.4 to k + 0.801; limit 0.2 < 0.4 → step to k + 1.001. 3 steps.
/// - cell K holds a sphere of radius 0.25 at K + 0.5: at K + 0.001 the field is
///   0.499 − 0.25 = 0.249 < `TOL`, so that iteration returns the hit at
///   t = K + 0.001 − 0.5.
///   Iterations: 2 + 3 (K − 1) steps + 1 hit = 3K. With K = 10: 30, hit at t = 9.501.
/// - without the wall limit (the per-wall step dropped) the ray steps 0.4 from 0.5 and
///   first reaches cell K at 0.5 + 0.4 · ceil((K − 0.5)/0.4) = 10.1 (24 steps, field
///   0.15 < `TOL`): 25 iterations, so a budget of 29 would reach the piece.
///
/// The f32 rounding of the positions (spacing < 1e-6 below 16) is far below the margins
/// (PAST = 1e-3; every limit met, 0.101 / 0.2 / 0.501 / 0.6 / 1.0, is ≥ 0.1 from 0.4).
#[test]
fn the_budget_counts_a_step_per_wall_crossed() {
    struct Flat;
    const TOL: f32 = 0.4;
    const K: i32 = 10;
    impl SdfField for Flat {
        fn distance(&self, x: f32, y: f32, z: f32) -> f32 {
            // a sphere of radius 0.25 in the cell at x = K, `TOL` everywhere else
            if x.floor() as i32 == K && y.floor() as i32 == 0 && z.floor() as i32 == 0 {
                let (a, b, c) = (x - (K as f32 + 0.5), y - 0.5, z - 0.5);
                (a * a + b * b + c * c).sqrt() - 0.25
            } else {
                TOL
            }
        }
        fn normal(&self, _x: f32, _y: f32, _z: f32) -> (f32, f32, f32) {
            (-1.0, 0.0, 0.0)
        }
        fn step_limit(&self, x: f32, _y: f32, _z: f32, dx: f32, _dy: f32, _dz: f32) -> f32 {
            (x.floor() + 1.0 - x) / dx + PAST / dx
        }
        fn wall_clearance(&self) -> f32 {
            0.25
        }
    }
    let col = SdfCollider::new_static(Box::new(Flat), Vec3Fix::ZERO, QuatFix::IDENTITY)
        .expect("a field without walls or with positive clearance");
    let run = |budget: usize| {
        let config = SdfCcdConfig {
            max_iterations: budget,
            tolerance: TOL,
            step_safety: 1.0,
            ..SdfCcdConfig::default()
        };
        ray_march_sdf(
            Vec3Fix::from_f32(0.5, 0.5, 0.5),
            Vec3Fix::from_f32(1.0, 0.0, 0.0),
            Fix128::from_f32(20.0),
            &col,
            &config,
        )
        .expect("the field's clearance is positive")
    };
    let needed = 3 * K as usize;
    assert!(
        run(needed - 1).is_none(),
        "{} iterations reached the piece: the wall-limited steps were not counted",
        needed - 1
    );
    let hit = run(needed).expect("3K iterations reach the piece");
    assert!(
        (hit.t.to_f64() - (f64::from(K) - 0.499)).abs() < 1e-4,
        "hit at {}",
        hit.t.to_f64()
    );
}

/// A field that breaks the contract (a sphere closer to the wall than the step passes
/// it) may be missed: pinned as an expected miss, so the contract stays visible.
///
/// Derivation (before any run): cell 0 reads 0.75, so from x = 0.5 the limit
/// (1 − 0.5) + PAST = 0.501 < 0.75 is taken: the crossing step is the limited one and
/// ends at 1.001, past the sphere's far side 1 + 3R = 1.0006. There the field is
/// (1.001 − 1.0004) − R = 4e-4 > tolerance and grows as the ray moves away (each step
/// doubles the gap; cell 2 and on read 0.5), so the ray leaves through t = 4 without a
/// hit (about 20 iterations of the default 64). A march that sees the piece (a limit
/// that stops on the wall instead of `PAST` beyond it: 1.0 → field 2e-4 → step to
/// 1.0002 → field 0 < tolerance) returns a hit and turns this red.
#[test]
fn a_piece_closer_to_the_wall_than_past_may_be_missed() {
    struct Close;
    const R: f32 = 2e-4;
    /// How far this field's limit goes past the wall (the march's `PAST`).
    const CLOSE_PAST: f32 = PAST;
    impl SdfField for Close {
        fn distance(&self, x: f32, y: f32, z: f32) -> f32 {
            let cell = x.floor() as i32;
            if cell == 1 {
                // a sphere just past the wall x = 1, nearer to it than `PAST`
                let (a, b, c) = (x - (1.0 + 2.0 * R), y - 0.5, z - 0.5);
                (a * a + b * b + c * c).sqrt() - R
            } else if cell == 0 {
                0.75
            } else {
                0.5
            }
        }
        fn normal(&self, _x: f32, _y: f32, _z: f32) -> (f32, f32, f32) {
            (-1.0, 0.0, 0.0)
        }
        fn step_limit(&self, x: f32, _y: f32, _z: f32, dx: f32, _dy: f32, _dz: f32) -> f32 {
            (x.floor() + 1.0 - x) / dx + CLOSE_PAST / dx
        }
        fn wall_clearance(&self) -> f32 {
            R
        }
    }
    let col = SdfCollider::new_static(Box::new(Close), Vec3Fix::ZERO, QuatFix::IDENTITY)
        .expect("a field without walls or with positive clearance");
    let config = SdfCcdConfig {
        tolerance: 1e-5,
        step_safety: 1.0,
        ..SdfCcdConfig::default()
    };
    let got = ray_march_sdf(
        Vec3Fix::from_f32(0.5, 0.5, 0.5),
        Vec3Fix::from_f32(1.0, 0.0, 0.0),
        Fix128::from_f32(4.0),
        &col,
        &config,
    )
    .expect("the field's clearance is positive");
    assert!(
        got.is_none(),
        "expected the contract-breaking piece to be stepped over"
    );
}

fn sphere_trace_all(walls: bool, r: f32) -> Tally {
    let field = Cells { walls };
    let config = SdfCcdConfig {
        step_safety: 1.0,
        max_iterations: 1 << 16,
        ..SdfCcdConfig::default()
    };
    let tol = f64::from(config.tolerance);
    let mut tally = Tally::default();
    for (o, d) in rays(1500) {
        let len = 14.0_f64;
        let disp = [d[0] * len, d[1] * len, d[2] * len];
        let disp = disp.map(|x| f64::from(x as f32));
        // truth: the first contact with any sphere (all lie inside their cells)
        let mut first: Option<f64> = None;
        let mut least = f64::INFINITY;
        for i in -SPAN..=SPAN {
            for j in -SPAN..=SPAN {
                for k in -SPAN..=SPAN {
                    let Some((c, rho)) = piece(i, j, k) else {
                        continue;
                    };
                    let oc = [o[0] - c[0], o[1] - c[1], o[2] - c[2]];
                    let a = disp[0] * disp[0] + disp[1] * disp[1] + disp[2] * disp[2];
                    let b = oc[0] * disp[0] + oc[1] * disp[1] + oc[2] * disp[2];
                    let rr = rho + f64::from(r);
                    let cc = oc[0] * oc[0] + oc[1] * oc[1] + oc[2] * oc[2] - rr * rr;
                    let disc = b * b - a * cc;
                    if disc >= 0.0 {
                        let s = (-b - disc.sqrt()) / a;
                        if (0.0..=1.0).contains(&s) {
                            first = Some(first.map_or(s, |f: f64| f.min(s)));
                        }
                    }
                    let s = (-b / a).clamp(0.0, 1.0);
                    let q = [
                        oc[0] + s * disp[0],
                        oc[1] + s * disp[1],
                        oc[2] + s * disp[2],
                    ];
                    least = least.min((q[0] * q[0] + q[1] * q[1] + q[2] * q[2]).sqrt() - rr);
                }
            }
        }
        let got = sphere_trace_sdf_field(
            Vec3Fix::from_f32(o[0] as f32, o[1] as f32, o[2] as f32),
            Vec3Fix::from_f32(disp[0] as f32, disp[1] as f32, disp[2] as f32),
            Fix128::from_f32(r),
            &field,
            &SdfFrame::IDENTITY,
            &config,
        )
        .expect("the sphere is within the clearance");
        match (first, got) {
            (Some(s), Some(hit)) => {
                tally.crossings += 1;
                if hit.t.to_f64() > s + 1e-4 {
                    tally.late += 1;
                }
            }
            (Some(_), None) => {
                tally.crossings += 1;
                tally.stepped_over += 1;
            }
            (None, _) if least < tol => tally.grazes += 1,
            (None, Some(_)) => {
                tally.misses += 1;
                tally.false_hits += 1;
            }
            (None, None) => tally.misses += 1,
        }
    }
    tally
}

/// A sphere no larger than the clearance, traced with the walls declared, meets every
/// piece it touches, its own cell's or a neighbour's.
#[test]
fn a_sphere_within_the_clearance_meets_every_piece() {
    let t = sphere_trace_all(true, 0.8 * CLEAR);
    println!("{t:?}");
    assert!(t.crossings >= 150, "too few contacts to judge: {t:?}");
    assert!(t.misses >= 150, "too few clear sweeps to judge: {t:?}");
    assert_eq!(t.stepped_over, 0, "{t:?}");
    assert_eq!(t.false_hits, 0, "{t:?}");
    assert_eq!(t.late, 0, "{t:?}");
}

/// The same sweeps with the walls undeclared miss contacts.
#[test]
fn a_sphere_trace_without_walls_misses_contacts() {
    let t = sphere_trace_all(false, 0.8 * CLEAR);
    println!("{t:?}");
    assert!(t.stepped_over >= 1, "{t:?}");
}

/// A sphere larger than the clearance moving along a wall: the centre's own cell holds
/// nothing near, the neighbour's piece is within the sphere's reach across the wall, so
/// the field at the centre cannot bound the contact. The trace refuses instead of
/// returning a silent miss.
#[test]
fn a_sphere_larger_than_the_clearance_is_refused() {
    let field = Cells { walls: true };
    let r = 2.0 * CLEAR;
    // reach = r (no margin) against the declared clearance; the f32 values are
    // the ones the trace compares
    let got = sphere_trace_sdf_field(
        Vec3Fix::from_f32(0.5, 0.5, 1.0 - 0.5 * CLEAR),
        Vec3Fix::from_f32(3.0, 0.0, 0.0),
        Fix128::from_f32(r),
        &field,
        &SdfFrame::IDENTITY,
        &SdfCcdConfig::default(),
    );
    assert_eq!(
        got,
        Err(WalledFieldRefusal::ReachOverClearance {
            reach: r,
            clearance: CLEAR
        })
    );
}

/// A modifier changes the distance in ways it does not declare, so it cannot keep a
/// walled field's clearance: wrapping one is refused at construction, and a field
/// without walls is accepted.
#[test]
fn a_modified_walled_field_is_refused() {
    assert_eq!(
        ModifiedSdf::new(Box::new(Cells { walls: true })).map(|_| ()),
        Err(WalledFieldRefusal::Walled { clearance: CLEAR })
    );
    assert!(ModifiedSdf::new(Box::new(Cells { walls: false })).is_ok());
}
