//! A column of PBF water built with `Fluid::new_block`.
//!
//! The lattice is checked against its closed form (`prod floor(extent/s) + 1`
//! particles, x-major order, exact dyadic coordinates), then the block is stepped
//! for a quarter of a second under gravity with no solid and no wall.
//!
//! MODEL: each substep of length `h = dt / substeps` adds `g h` to every velocity,
//! moves the particles by `v h`, then corrects positions with the density
//! constraint, XSPH viscosity and cohesion. Those corrections are pairwise and
//! cancel in the sum over the particles (equal masses), so the centre of mass
//! follows the semi-implicit Euler free fall from rest exactly:
//! `y0 - y_N = g h^2 N (N + 1) / 2` after `N` substeps. Vorticity confinement is
//! not pairwise, so this example turns it off; frame damping is off by default.
//! The discrete fall exceeds the continuous `g t^2 / 2` (`t = N h`) by exactly
//! `g t h / 2`, the integrator's first-order term, which shrinks with `h`.
//! Here `g = 10`, `h = 1/120 s`, `N = 30`: 0.322917 m against 0.3125 m, a gap of
//! 0.010417 m.
//!
//! Bound on the comparison: in `Fix128` (ulp `2^-64` m) the gravity increment and
//! the velocity recomputed from the moved position round once each per substep, and
//! each of the `iterations` density corrections rounds a particle's position once
//! (the pair terms themselves cancel exactly); a velocity error made at substep `k`
//! moves the position for the remaining `N - k` substeps, so the centre of mass is
//! off by at most `(iterations + 4) N (N + 1) / 2` ulp. The heights are summed
//! exactly in `Fix128` and converted to f64 once, one rounding of each sum.
//!
//! ```bash
//! cargo run --release --example fluid_block_column --features std
//! ```

use alice_physics_core::fluid::{Fluid, FluidConfig};
use alice_physics_core::math::{Fix128, Vec3Fix};

fn main() {
    let spacing = Fix128::from_ratio(1, 10);
    let min = Vec3Fix::ZERO;
    let max = Vec3Fix::new(
        Fix128::from_ratio(3, 10),
        Fix128::from_ratio(5, 10),
        Fix128::from_ratio(3, 10),
    );
    let config = FluidConfig {
        vorticity_strength: Fix128::ZERO,
        ..FluidConfig::default()
    };
    let mut fluid = Fluid::new_block(min, max, spacing, config);

    // 4 x 6 x 4 lattice: floor(0.3/0.1)+1, floor(0.5/0.1)+1, floor(0.3/0.1)+1
    let (nx, ny, nz) = (4usize, 6usize, 4usize);
    println!(
        "particles: {} (closed form {})",
        fluid.particle_count(),
        nx * ny * nz
    );
    assert_eq!(fluid.particle_count(), nx * ny * nz);
    // x-major: index = (ix * ny + iy) * nz + iz
    let probe = (2 * ny + 3) * nz + 1;
    let p = fluid.positions[probe];
    println!(
        "particle {probe} sits at ({:.3}, {:.3}, {:.3})",
        p.x.to_f64(),
        p.y.to_f64(),
        p.z.to_f64()
    );
    assert!(
        (p.x.to_f64() - 0.2).abs() < 1e-12
            && (p.y.to_f64() - 0.3).abs() < 1e-12
            && (p.z.to_f64() - 0.1).abs() < 1e-12
    );

    // the sum of the heights, exact in Fix128; its mean is the centre of mass
    let height_sum = |f: &Fluid| {
        f.positions
            .iter()
            .fold(Fix128::ZERO, |acc, q| acc + q.y)
            .to_f64()
    };
    let n_particles = fluid.particle_count() as f64;
    let s0 = height_sum(&fluid);
    let frame = Fix128::from_ratio(1, 60);
    let frames = 15;
    for _ in 0..frames {
        fluid.step(frame).expect("no solid of this fluid has walls");
    }
    let s1 = height_sum(&fluid);
    let fall = (s0 - s1) / n_particles;

    let g = 10.0;
    let substeps = fluid.config.substeps;
    let h = 1.0 / (60.0 * substeps as f64);
    let n = (frames * substeps) as f64;
    let t = n * h;
    let discrete = g * h * h * n * (n + 1.0) / 2.0;
    let continuous = g * t * t / 2.0;
    let first_order = g * t * h / 2.0;

    let ulp = 1.0 / 18_446_744_073_709_551_616.0; // 2^-64, exact
    let fixed = (fluid.config.iterations as f64 + 4.0) * n * (n + 1.0) / 2.0 * ulp;
    let float = (s0.abs() + s1.abs()) * f64::EPSILON / n_particles + 8.0 * f64::EPSILON;
    let bound = fixed + float;
    println!(
        "centre of mass fell {fall:.9} m in {t} s: discrete closed form {discrete:.9} m \
         (|d| {:.2e}, bound {bound:.2e}), continuous {continuous:.9} m, gap {:.9} m = g t h / 2 {first_order:.9} m",
        (fall - discrete).abs(),
        fall - continuous,
    );
    assert!((fall - discrete).abs() <= bound, "{fall} vs {discrete}");
    assert!((fall - continuous - first_order).abs() <= bound + 4.0 * f64::EPSILON);
}
