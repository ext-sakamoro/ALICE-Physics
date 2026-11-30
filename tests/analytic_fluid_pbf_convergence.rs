//! The PBF density constraint converges: more constraint iterations do not make the density
//! worse, and ten reach the module's own pass line.
//!
//! Scene: fluid on the rest lattice `(i + 1/2) s` filling a 0.8 m tank 0.6 m deep, the tank
//! given only by its SDF (a density-map solid), s = 0.1 m, h = 2 s. From that one state, one
//! substep with `k` constraint iterations, `k = 1..=10`. The density each particle reports is
//! the one the last iteration measured, after `k - 1` corrections.
//!
//! Pass lines (the module's own, `analytic_fluid_pbf_density.rs`, fixed before any change to the
//! iteration):
//! - the RMS of the density constraint `rho / rho_0 - 1` (the quantity the solve reduces) over
//!   the measured particles does not increase from `k` to `k + 1`, for every `k` from 1 to 10;
//! - after ten iterations the mean `|rho / rho_0 - 1|` of the particles within one kernel radius
//!   of the floor or a wall, and of the interior particles, are each at most 2 %.
//!
//! Measured set: every particle more than one kernel radius below the free surface. Within that
//! band the fluid is under-dense by design (the negative branch of the constraint is weighted
//! out at the surface), so its density is not a convergence measure. The interior starts at
//! exactly rest density (the lattice is calibrated), so a per-group monotone line would be red
//! for any iteration: the first wall correction necessarily disturbs it.
//!
//! Measured on the solver this test was written against (red, relaxation 1): the constraint
//! residual rises again after `k = 4`; at `k = 10` walls 1.45 %, interior 4.88 %.

use alice_physics_core::fluid::{Fluid, FluidConfig};
use alice_physics_core::math::{Fix128, QuatFix, Vec3Fix};
use alice_physics_core::sdf_collider::{ClosureSdf, SdfCollider};

const S: f64 = 0.1;
const W: f64 = 0.8;
const DEPTH: f64 = 0.6;
const RHO0: f64 = 1000.0;
const PASS: f64 = 0.02;

fn fx(x: f64) -> Fix128 {
    Fix128::from_f64(x)
}

fn v(x: f64, y: f64, z: f64) -> Vec3Fix {
    Vec3Fix::new(fx(x), fx(y), fx(z))
}

fn box_sdf(p: [f32; 3], lo: [f32; 3], hi: [f32; 3]) -> f32 {
    let q: Vec<f32> = (0..3).map(|i| (lo[i] - p[i]).max(p[i] - hi[i])).collect();
    let outside = q.iter().map(|x| x.max(0.0).powi(2)).sum::<f32>().sqrt();
    let inside = q[0].max(q[1]).max(q[2]).min(0.0);
    outside + inside
}

fn tank() -> SdfCollider {
    let (w, l, t) = (W as f32, (2.0 * S) as f32, (2.0 * DEPTH) as f32);
    let f = move |p: [f32; 3]| {
        let outer = box_sdf(p, [-l, -l, -l], [w + l, t, w + l]);
        let hole = box_sdf(p, [0.0, 0.0, 0.0], [w, t + 1.0, w]);
        outer.max(-hole)
    };
    let g = f;
    let field = ClosureSdf::new(
        move |x, y, z| f([x, y, z]),
        move |x, y, z| {
            let e = 1e-4_f32;
            let p = [x, y, z];
            let mut n = [0.0_f32; 3];
            for a in 0..3 {
                let (mut p1, mut p0) = (p, p);
                p1[a] += e;
                p0[a] -= e;
                n[a] = (g(p1) - g(p0)) / (2.0 * e);
            }
            let l = (n[0] * n[0] + n[1] * n[1] + n[2] * n[2]).sqrt().max(1e-12);
            (n[0] / l, n[1] / l, n[2] / l)
        },
    );
    SdfCollider::new_static(Box::new(field), Vec3Fix::ZERO, QuatFix::IDENTITY)
}

/// (wall, interior) mean `|rho / rho_0 - 1|` and the RMS of the density constraint
/// `rho / rho_0 - 1` over both groups, after one substep with `k` iterations
fn residuals(k: usize) -> (f64, f64, f64) {
    let s = fx(S);
    let h = s * Fix128::from_int(2);
    let (nx, ny) = ((W / S).round() as i64, (DEPTH / S).round() as i64);
    let mut pts = Vec::new();
    for i in 0..nx {
        for j in 0..ny {
            for kk in 0..nx {
                pts.push(v((i as f64 + 0.5) * S, (j as f64 + 0.5) * S, (kk as f64 + 0.5) * S));
            }
        }
    }
    let config = FluidConfig {
        rest_spacing: s,
        kernel_radius: h,
        rest_density: fx(RHO0),
        particle_mass: FluidConfig::lattice_mass(fx(RHO0), h, s),
        substeps: 1,
        iterations: k,
        ..FluidConfig::default()
    };
    let r = 2.0 * S + 0.3;
    let mut fluid = Fluid::new(pts, config).with_sdf_body(
        tank(),
        v(-r, -r, -r),
        v(W + r, DEPTH + 2.0 * S, W + r),
    );
    fluid.step(Fix128::from_ratio(1, 120));
    let hf = 2.0 * S;
    let (mut wall, mut nw, mut inner, mut ni, mut sq) = (0.0, 0usize, 0.0, 0usize, 0.0);
    for (p, d) in fluid.positions.iter().zip(&fluid.densities) {
        let (x, y, z) = (p.x.to_f64(), p.y.to_f64(), p.z.to_f64());
        // within one kernel radius of the free surface the fluid is under-dense by design
        // (the negative branch is weighted out there), so it is not a convergence measure
        if y > DEPTH - hf {
            continue;
        }
        let c = d.to_f64() / RHO0 - 1.0;
        sq += c * c;
        let e = c.abs();
        if y < hf || x < hf || z < hf || x > W - hf || z > W - hf {
            wall += e;
            nw += 1;
        } else {
            inner += e;
            ni += 1;
        }
    }
    assert!(nw > 0 && ni > 0, "both groups measured ({nw} wall, {ni} interior)");
    (wall / nw as f64, inner / ni as f64, (sq / (nw + ni) as f64).sqrt())
}

#[test]
fn more_constraint_iterations_do_not_raise_the_constraint_residual() {
    let series: Vec<(f64, f64, f64)> = (1..=10).map(residuals).collect();
    for (k, (w, i, r)) in series.iter().enumerate() {
        eprintln!(
            "k = {:2}: wall {:.4} %, interior {:.4} %, constraint RMS {:.4} %",
            k + 1,
            w * 100.0,
            i * 100.0,
            r * 100.0
        );
    }
    for k in 1..series.len() {
        let r0 = series[k - 1].2;
        let r1 = series[k].2;
        assert!(r1 <= r0, "constraint RMS rose from k = {k} to k = {}: {r0} -> {r1}", k + 1);
    }
}

#[test]
fn ten_constraint_iterations_meet_the_density_pass_line() {
    let (w, i, _) = residuals(10);
    eprintln!("k = 10: wall {:.4} %, interior {:.4} %", w * 100.0, i * 100.0);
    assert!(w <= PASS, "wall density error after 10 iterations {w}");
    assert!(i <= PASS, "interior density error after 10 iterations {i}");
}
