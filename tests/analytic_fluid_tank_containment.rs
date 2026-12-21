//! Water stays inside its tank: [`Fluid::box_boundary`] as the only wall.
//!
//! # Law
//!
//! The tank is a solid. No fluid particle may be found outside it: a particle beyond a
//! wall or below the floor is water that passed through a solid. A block that fills the
//! tank from wall to wall and up to half the wall height is released from rest under
//! gravity. Its centre of mass can only fall (the water starts at rest and the solver
//! only removes energy), so no water reaches the open top at twice the block height
//! either: the closed box `[tank_min, tank_max]` is the region every particle must stay in.
//!
//! # Gate
//!
//! Every frame of 120 steps of 1/60 s, every particle is read back through `to_f64` and
//! counted outside when any coordinate lies outside `[tank_min, tank_max]` by more than
//! `TOL`. The count is taken with plain `f64` comparisons on the read-back positions,
//! not with the solver's own predicates. The gate is 0 outside, at any frame.
//!
//! The scene is run at the solver's lowest effort (1 iteration, 1 substep per step), where
//! the boundary particles alone let water through, and at the defaults. A run that reads
//! no particle fails (the gate compared nothing).
//!
//! # Probe [own]
//!
//! Measured with the boundary particles as the only wall (2026-12-20, this scene):
//!
//! - 1 iteration, 1 substep: 4 particles past a face at frame 6, 140 at frame 17, the
//!   farthest 0.51 m outside and falling. In a world run of the same block (1 world
//!   substep) one particle reached y = -3.2 m.
//! - defaults (10 iterations, 2 substeps): 8 particles past a face at frame 98, at most
//!   3.8 mm outside, inside the first boundary shell (s/2 = 50 mm out). The particle wall
//!   has no surface of its own; the tank face is the wall this gate holds to.

use alice_physics_core::fluid::{Fluid, FluidConfig};
use alice_physics_core::math::{Fix128, Vec3Fix};

/// Read-back tolerance (m). Coordinates stay within a few metres, where `to_f64` rounds to
/// within 4.4e-16 m; 1e-12 m is far below any leak (a spacing is 0.1 m) and far above
/// rounding.
const TOL: f64 = 1e-12;
const N: usize = 8;
const FRAMES: usize = 120;

fn fx(v: f64) -> Fix128 {
    Fix128::from_f64(v)
}

/// The block fills the tank floor wall to wall; the tank is twice the block height.
fn tank_scene(iterations: usize, substeps: usize) -> (Fluid, [f64; 3], [f64; 3]) {
    let s = 0.1;
    let sf = fx(s);
    let at = |i: usize| fx((i as f64 + 0.5) * s);
    let mut pts = Vec::new();
    for i in 0..N {
        for j in 0..N {
            for k in 0..N {
                pts.push(Vec3Fix::new(at(i), at(j), at(k)));
            }
        }
    }
    let side = N as f64 * s;
    let lo = [0.0, 0.0, 0.0];
    let hi = [side, 2.0 * side, side];
    let h = sf * Fix128::from_int(2);
    let rho = Fix128::from_int(1000);
    let cfg = FluidConfig {
        kernel_radius: h,
        rest_spacing: sf,
        particle_mass: FluidConfig::lattice_mass(rho, h, sf),
        rest_density: rho,
        iterations,
        substeps,
        ..FluidConfig::default()
    };
    let wall = Fluid::box_boundary(
        Vec3Fix::ZERO,
        Vec3Fix::new(fx(hi[0]), fx(hi[1]), fx(hi[2])),
        sf,
        2,
    );
    let tank = Fluid::new(pts, cfg)
        .with_boundary(wall)
        .with_tank(Vec3Fix::ZERO, Vec3Fix::new(fx(hi[0]), fx(hi[1]), fx(hi[2])))
        .expect("a tank with positive sides");
    (tank, lo, hi)
}

/// The first frame with a particle outside, and how many, or `None`; panics when no
/// particle was read.
fn first_escape(mut fluid: Fluid, lo: [f64; 3], hi: [f64; 3]) -> Option<(usize, usize)> {
    let dt = fx(1.0 / 60.0);
    let mut read = 0usize;
    for frame in 0..FRAMES {
        fluid.step(dt).expect("step");
        let mut out = 0;
        for p in &fluid.positions {
            read += 1;
            let c = [p.x.to_f64(), p.y.to_f64(), p.z.to_f64()];
            if (0..3).any(|a| c[a] < lo[a] - TOL || c[a] > hi[a] + TOL) {
                out += 1;
            }
        }
        if out > 0 {
            return Some((frame, out));
        }
    }
    assert_eq!(
        read,
        FRAMES * N * N * N,
        "compared every particle of every frame"
    );
    None
}

#[test]
fn water_stays_in_the_tank_at_one_iteration() {
    let (fluid, lo, hi) = tank_scene(1, 1);
    let escape = first_escape(fluid, lo, hi);
    println!("1 iteration, 1 substep: first escape {escape:?}");
    assert_eq!(
        escape, None,
        "water left the tank (frame, particles outside)"
    );
}

#[test]
fn water_stays_in_the_tank_at_the_defaults() {
    let d = FluidConfig::default();
    let (fluid, lo, hi) = tank_scene(d.iterations, d.substeps);
    let escape = first_escape(fluid, lo, hi);
    println!("defaults: first escape {escape:?}");
    assert_eq!(
        escape, None,
        "water left the tank (frame, particles outside)"
    );
}
