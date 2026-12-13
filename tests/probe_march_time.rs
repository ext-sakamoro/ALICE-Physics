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
#![allow(unused_imports, dead_code, clippy::all)]

use alice_physics_core::math::{Fix128, QuatFix, Vec3Fix};
use alice_physics_core::sdf_ccd::{
    ray_march_sdf, sphere_trace_sdf_field, try_sphere_trace_sdf_field, SdfCcdConfig, SdfCcdRefusal,
};
use alice_physics_core::sdf_collider::{SdfCollider, SdfField, SdfFrame, SdfUnion};
use alice_physics_core::sim_modifier::{ModifiedSdf, ModifierRefusal};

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

/// Counts field evaluations (one per march iteration).
struct Counting<'a> {
    inner: &'a Cells,
    n: core::cell::Cell<u64>,
}
impl alice_physics_core::sdf_collider::SdfQuery for Counting<'_> {
    fn query_distance(&self, x: f32, y: f32, z: f32) -> f32 {
        self.n.set(self.n.get() + 1);
        self.inner.distance(x, y, z)
    }
    fn query_normal(&self, x: f32, y: f32, z: f32) -> (f32, f32, f32) {
        self.inner.normal(x, y, z)
    }
    fn query_step_limit(&self, x: f32, y: f32, z: f32, dx: f32, dy: f32, dz: f32) -> f32 {
        self.inner.step_limit(x, y, z, dx, dy, dz)
    }
    fn query_wall_clearance(&self) -> f32 {
        self.inner.wall_clearance()
    }
    fn query_walled(&self) -> bool {
        self.inner.walled()
    }
}

#[test]
#[ignore = "timing probe"]
fn probe_march_iteration_time() {
    let field = Cells { walls: true };
    let config = SdfCcdConfig::default();
    let frame = SdfFrame::IDENTITY;
    let r = Fix128::from_ratio(1, 100);
    let mut rng: u64 = 0x9E37_79B9_7F4A_7C15;
    let mut u = || {
        rng = rng.wrapping_mul(6_364_136_223_846_793_005).wrapping_add(1);
        ((rng >> 33) as f64 / f64::from(u32::MAX)) * 2.0 - 1.0
    };
    let rays: Vec<(Vec3Fix, Vec3Fix)> = (0..20_000)
        .map(|_| {
            let s = Vec3Fix::new(
                Fix128::from_f64(u() * 4.0),
                Fix128::from_f64(u() * 4.0),
                Fix128::from_f64(u() * 4.0),
            );
            let d = Vec3Fix::new(
                Fix128::from_f64(u() * 2.0),
                Fix128::from_f64(u() * 2.0),
                Fix128::from_f64(u() * 2.0),
            );
            (s, d)
        })
        .collect();
    let mut per_eval: Vec<f64> = Vec::new();
    for round in 0..21 {
        let q = Counting {
            inner: &field,
            n: core::cell::Cell::new(0),
        };
        let t0 = std::time::Instant::now();
        for &(s, d) in &rays {
            let before = q.n.get();
            let a = std::time::Instant::now();
            let _ =
                try_sphere_trace_sdf_field(s, d, r, &q, &frame, &config).expect("within clearance");
            let ns = a.elapsed().as_nanos() as f64;
            let k = q.n.get() - before;
            if round > 0 && k > 0 {
                per_eval.push(ns / k as f64);
            }
        }
        let el = t0.elapsed().as_nanos() as f64;
        println!(
            "TEV|round={round} mean_ns_per_eval={:.2} evals={}",
            el / q.n.get() as f64,
            q.n.get()
        );
    }
    per_eval.sort_by(|a, b| a.partial_cmp(b).expect("finite"));
    let at = |p: f64| per_eval[((per_eval.len() - 1) as f64 * p).round() as usize];
    println!("TEV|samples={} (rays of rounds 1..20, ns per evaluation per ray, timer included) median={:.2} p90={:.2} p99={:.2} K={}", per_eval.len(), at(0.5), at(0.9), at(0.99), config.max_iterations);
}
