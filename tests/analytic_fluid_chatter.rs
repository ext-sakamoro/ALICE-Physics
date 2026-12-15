//! Measures the chatter of a resting PBF column under each candidate cause, one change at a
//! time, with the paper's XSPH strength.
//!
//! The scene is the 4 x 8 x 4 column of `fluid_pbf_rest_column` (two layers of boundary
//! particles, the lattice-calibrated mass, frames of 1/60 s). The metric is the largest
//! particle speed over frames 240-300 and over frames 840-900. Every row uses XSPH
//! `c = 0.01` (Macklin and Muller 2013) and changes one parameter from the default:
//!
//! - relaxation 1 / 0.5 / 0.25 (Jacobi over-correction)
//! - artificial pressure `k` = 0.0001 / 0.001 (`n = 4`, `dq = 0.2 h`; tensile instability)
//! - kernel radius 2.5 s / 3 s (more neighbours, the mass recalibrated to the lattice)
//! - vorticity confinement off
//! - iterations doubled
//!
//! A measurement, not a pass/fail oracle: it prints the table and asserts only that every
//! speed is finite. It runs for tens of minutes (11 variants x 900 frames), so it is ignored
//! by default:
//!
//! ```bash
//! cargo test --release --test analytic_fluid_chatter -- --ignored --nocapture
//! ```
//!
//! Author: Moroya Sakamoto

use alice_physics_core::fluid::{Fluid, FluidConfig};
use alice_physics_core::math::{Fix128, Vec3Fix};

fn column(config: FluidConfig) -> Fluid {
    let s = config.rest_spacing;
    let half = s / Fix128::from_int(2);
    let (nx, ny, nz) = (4i64, 8i64, 4i64);
    let fluid = Fluid::new_block(
        Vec3Fix::new(half, half, half),
        Vec3Fix::new(
            Fix128::from_int(nx) * s - half,
            Fix128::from_int(ny) * s - half,
            Fix128::from_int(nz) * s - half,
        ),
        s,
        config,
    );
    let max = Vec3Fix::new(
        Fix128::from_int(nx) * s,
        Fix128::from_int(2 * ny) * s,
        Fix128::from_int(nz) * s,
    );
    fluid.with_boundary(Fluid::box_boundary(Vec3Fix::ZERO, max, s, 2))
}

/// Largest speed over frames 240-300 and 840-900
fn chatter(config: FluidConfig) -> (f64, f64) {
    let mut fluid = column(config);
    let dt = Fix128::from_ratio(1, 60);
    let (mut early, mut late) = (0.0f64, 0.0f64);
    for frame in 1..=900 {
        fluid.step(dt).expect("no solid of this fluid has walls");
        let in_early = (240..=300).contains(&frame);
        let in_late = (840..=900).contains(&frame);
        if in_early || in_late {
            let v = fluid
                .velocities
                .iter()
                .map(|v| v.length().to_f64())
                .fold(0.0, f64::max);
            if in_early {
                early = early.max(v);
            } else {
                late = late.max(v);
            }
        }
    }
    (early, late)
}

#[test]
#[ignore = "runtime: 11 variants x 900 frames, tens of minutes; run with --ignored"]
fn chatter_table_of_a_resting_column() {
    let paper = FluidConfig {
        viscosity: Fix128::from_ratio(1, 100),
        ..FluidConfig::default()
    };
    let with_h = |num: i64, den: i64| {
        let h = paper.rest_spacing * Fix128::from_ratio(num, den);
        FluidConfig {
            kernel_radius: h,
            particle_mass: FluidConfig::lattice_mass(paper.rest_density, h, paper.rest_spacing),
            ..paper
        }
    };
    let rows: Vec<(&str, FluidConfig)> = vec![
        ("default (c = 0.3)", FluidConfig::default()),
        ("c = 0.01", paper),
        (
            "c = 0.01, relaxation 0.5",
            FluidConfig {
                relaxation: Fix128::from_ratio(1, 2),
                ..paper
            },
        ),
        (
            "c = 0.01, relaxation 0.25",
            FluidConfig {
                relaxation: Fix128::from_ratio(1, 4),
                ..paper
            },
        ),
        (
            "c = 0.01, s_corr k = 0.0001",
            FluidConfig {
                artificial_pressure: Fix128::from_ratio(1, 10_000),
                ..paper
            },
        ),
        (
            "c = 0.01, s_corr k = 0.001",
            FluidConfig {
                artificial_pressure: Fix128::from_ratio(1, 1000),
                ..paper
            },
        ),
        ("c = 0.01, h = 2.5 s", with_h(5, 2)),
        ("c = 0.01, h = 3 s", with_h(3, 1)),
        (
            "c = 0.01, vorticity off",
            FluidConfig {
                vorticity_strength: Fix128::ZERO,
                ..paper
            },
        ),
        (
            "c = 0.01, iterations 20",
            FluidConfig {
                iterations: 2 * paper.iterations,
                ..paper
            },
        ),
    ];
    println!("| variant | max speed, frames 240-300 (m/s) | max speed, frames 840-900 (m/s) |");
    println!("|---|---|---|");
    for (name, config) in rows {
        let (early, late) = chatter(config);
        println!("| {name} | {early:.4} | {late:.4} |");
        assert!(
            early.is_finite() && late.is_finite(),
            "{name}: speeds {early} {late}"
        );
    }
}
