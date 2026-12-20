//! Step time of a block of water as the bindings' `addWaterBlock` makes it, at 1184 to
//! 16322 particles in all (water and tank; the bindings cap the total at 16384): a lattice at 0.1 m in a tank that fits it, under the default solver
//! (8 world substeps per step, so 8 water steps of `dt / 8`, each with the water's own 2
//! substeps of 10 iterations), timed over world steps of 1/60 s after 3 warm-up steps.
//! Prints one line per size:
//!
//!   WATER|particles=<n>|boundary=<m>|median_ms=<t>|max_ms=<t>|per_water_step_ms=<t>|frames=<k>
//!
//! Run with `cargo run --release --example water_block_step_time [largest total count]`.
//! Without a count it runs the two smallest sizes (up to 2080 particles in all, about half a
//! minute): the larger ones take seconds per step, so pass 16384 for the full table.
//!
//! Author: Moroya Sakamoto

use alice_physics_core::fluid::{Fluid, FluidConfig};
use alice_physics_core::fluid_participant::FluidParticipant;
use alice_physics_core::math::{Fix128, Vec3Fix};
use alice_physics_core::solver::{PhysicsWorld, SolverConfig};
use std::time::Instant;

fn fx(x: f64) -> Fix128 {
    Fix128::from_f64(x)
}

/// The world with one block of `nx * ny * nz` particles at spacing `s`, made as
/// `addWaterBlock` makes it: rest density 1000 kg/m³, kernel 2 s, lattice mass, the
/// world's gravity, a tank of 2 shells around the block
fn world(nx: usize, ny: usize, nz: usize, s: f64) -> (PhysicsWorld, usize, usize) {
    let mut w = PhysicsWorld::new(SolverConfig::default());
    let sf = fx(s);
    let at = |i: usize| fx((i as f64 + 0.5) * s);
    let mut pts = Vec::with_capacity(nx * ny * nz);
    for i in 0..nx {
        for j in 0..ny {
            for k in 0..nz {
                pts.push(Vec3Fix::new(at(i), at(j), at(k)));
            }
        }
    }
    let rho = Fix128::from_int(1000);
    let h = sf * Fix128::from_int(2);
    let cfg = FluidConfig {
        rest_density: rho,
        kernel_radius: h,
        rest_spacing: sf,
        particle_mass: FluidConfig::lattice_mass(rho, h, sf),
        gravity: w.config.gravity,
        ..FluidConfig::default()
    };
    let top = Vec3Fix::new(
        fx(nx as f64 * s),
        fx(ny as f64 * s * 2.0),
        fx(nz as f64 * s),
    );
    let tank = Fluid::box_boundary(Vec3Fix::ZERO, top, sf, 2);
    let m = tank.len();
    let n = pts.len();
    let water = FluidParticipant::new(Fluid::new(pts, cfg).with_boundary(tank)).expect("water");
    w.add_participant_typed(water).expect("registered");
    (w, n, m)
}

fn main() {
    let largest: usize = std::env::args()
        .nth(1)
        .and_then(|a| a.parse().ok())
        .unwrap_or(2080);
    let sizes = [(8, 4, 8), (8, 8, 8), (16, 4, 16), (16, 8, 16), (23, 16, 23)];
    for (nx, ny, nz) in sizes {
        let substeps = SolverConfig::default().substeps as f64;
        let (mut w, n, m) = world(nx, ny, nz, 0.1);
        if n + m > largest {
            continue;
        }
        let dt = fx(1.0 / 60.0);
        for _ in 0..3 {
            w.step(dt).expect("step");
        }
        #[allow(
            clippy::disallowed_methods,
            reason = "timing harness: the wall clock times the frames and never feeds the simulation"
        )]
        let mut ms: Vec<f64> = (0..20)
            .map(|_| {
                let t = Instant::now();
                w.step(dt).expect("step");
                t.elapsed().as_secs_f64() * 1e3
            })
            .collect();
        ms.sort_by(f64::total_cmp);
        println!(
            "WATER|particles={n}|boundary={m}|median_ms={:.1}|max_ms={:.1}|per_water_step_ms={:.1}|frames={}",
            ms[ms.len() / 2],
            ms[ms.len() - 1],
            ms[ms.len() / 2] / substeps,
            ms.len()
        );
    }
}
