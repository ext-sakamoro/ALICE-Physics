//! A block of fluid streaming through a box that is periodic on every axis.
//!
//! The lattice fills the box exactly, so with the periodic images it has no free surface:
//! every particle has the rest density, and a uniform stream keeps it while the particles
//! leave through one face and come back through the opposite one.
//!
//! Run: `cargo run --release --example fluid_periodic_stream`
//!
//! Author: Moroya Sakamoto

use alice_physics_core::fluid::{Fluid, FluidConfig, PeriodicAxis};
use alice_physics_core::math::{Fix128, Vec3Fix};

fn main() {
    let base = FluidConfig {
        gravity: Vec3Fix::ZERO,
        ..FluidConfig::default()
    };
    let s = base.rest_spacing;
    let k = 6;
    let lo = Fix128::ZERO;
    let hi = s * Fix128::from_int(k);
    let Some(axis) = PeriodicAxis::new(lo, hi) else {
        eprintln!("the box is empty");
        return;
    };
    let config = FluidConfig {
        periodic: [Some(axis); 3],
        ..base
    };

    let half = s / Fix128::from_int(2);
    let mut positions = Vec::new();
    for z in 0..k {
        for y in 0..k {
            for x in 0..k {
                positions.push(Vec3Fix::new(
                    lo + half + s * Fix128::from_int(x),
                    lo + half + s * Fix128::from_int(y),
                    lo + half + s * Fix128::from_int(z),
                ));
            }
        }
    }
    let mut fluid = Fluid::new(positions, config);
    for v in &mut fluid.velocities {
        *v = Vec3Fix::new(Fix128::from_int(2), Fix128::ZERO, Fix128::ZERO);
    }

    println!(
        "period [{:.3}, {:.3}) m on x, y and z, {} particles",
        axis.lo().to_f64(),
        axis.hi().to_f64(),
        fluid.particle_count()
    );
    for frame in 1..=60 {
        fluid
            .step(Fix128::from_ratio(1, 60))
            .expect("no solid of this fluid has walls");
        if frame % 15 == 0 {
            let rho = fluid.densities[0] / config.rest_density;
            let x0 = fluid.positions[0].x;
            println!(
                "frame {frame:>2}: particle 0 at x = {:.4} m, density / rho_0 = {:.12}",
                x0.to_f64(),
                rho.to_f64()
            );
        }
    }
}
