//! The ground resistance of a solid (`Fluid::set_ground_resistance`): how far a body of fluid
//! slides on level ground, against the closed form `v / k`.
//!
//! First a single particle under full load, for three substep widths: its way is `v / k` for each.
//! Then a block that has settled on the ground for a second and is thrown along it. Without cohesion
//! and friction it comes apart; every piece is slowed by itself, and since the ground carries them
//! all the middle still goes `v / k`. For each it prints the way of the middle, the impulse the
//! ground received against the momentum `m v` the fluid lost, the time the ground carried the
//! largest piece, and the largest number of connected pieces met in a step.
//!
//! ```bash
//! cargo run --release --example fluid_ground_resistance_stop --features std
//! ```
//!
//! Author: Moroya Sakamoto

use alice_physics_core::fluid::{Fluid, FluidConfig, GroundDrag, GroundResistance};
use alice_physics_core::math::{Fix128, QuatFix, Vec3Fix};
use alice_physics_core::sdf_collider::{ClosureSdf, SdfCollider};

const G: f64 = 9.81;
/// Share of the speed lost per second (1/s)
const K: f64 = 10.0;
/// Speed of the throw (m/s)
const V: f64 = 1.0;

fn fix(x: f64) -> Fix128 {
    Fix128::from_f64(x)
}

fn on_ground(points: Vec<Vec3Fix>, config: FluidConfig) -> Fluid {
    let ground = SdfCollider::new_static(
        Box::new(ClosureSdf::new(|_, y, _| y, |_, _, _| (0.0, 1.0, 0.0))),
        Vec3Fix::ZERO,
        QuatFix::IDENTITY,
    )
    .expect("a field without walls");
    let mut fluid = Fluid::new(points, config)
        .with_sdf_body(
            ground,
            Vec3Fix::new(fix(-0.8), fix(-0.1), fix(-0.8)),
            Vec3Fix::new(fix(1.2), fix(0.2), fix(1.2)),
        )
        .expect("the field has no walls");
    let k = GroundResistance::new(fix(K)).expect("not negative");
    assert!(fluid.set_ground_resistance(0, k));
    fluid
}

fn middle(fluid: &Fluid) -> f64 {
    let sum: f64 = fluid.positions.iter().map(|p| p.x.to_f64()).sum();
    sum / fluid.particle_count() as f64
}

/// Throws the fluid along `x` at [`V`] and prints one row
fn throw(name: &str, fluid: &mut Fluid) {
    for v in &mut fluid.velocities {
        v.x = v.x + fix(V);
    }
    let from = middle(fluid);
    let mut taken = GroundDrag::ZERO;
    let mut most = 0;
    for _ in 0..120 {
        fluid
            .step(Fix128::from_ratio(1, 60))
            .expect("the field has no walls");
        let step = fluid.ground_resistance_impulses()[0];
        taken.impulse = taken.impulse + step.impulse;
        taken.loaded_time = taken.loaded_time + step.loaded_time;
        most = most.max(fluid.pieces().unwrap_or_else(|| fluid.count_pieces()));
    }
    let k = fluid.ground_resistance(0).expect("one solid").value();
    let mass = fluid.config.particle_mass.to_f64() * fluid.particle_count() as f64;
    println!(
        "{name:26} {:8.4} {:8.4} {:10.4} {:10.4} {:8.3} {most:7}",
        middle(fluid) - from,
        V / k.to_f64(),
        taken.impulse.x.to_f64(),
        mass * V,
        taken.loaded_time.to_f64(),
    );
}

fn main() {
    println!("                              way_m    v/k_m  got_N_s    m_v_N_s  time_s  pieces");
    let config = FluidConfig {
        gravity: Vec3Fix::new(Fix128::ZERO, fix(-G), Fix128::ZERO),
        ..FluidConfig::default()
    };
    for substeps in [1, 2, 4] {
        let sized = FluidConfig { substeps, ..config };
        let mut point = on_ground(vec![Vec3Fix::ZERO], sized);
        throw(&format!("one particle, {substeps} substep(s)"), &mut point);
    }

    let s = config.rest_spacing.to_f64();
    let at = |k: i32| (f64::from(k) + 0.5) * s;
    let mut points = Vec::new();
    for a in 0..5 {
        for b in 0..2 {
            for c in 0..5 {
                points.push(Vec3Fix::new(fix(at(a)), fix(at(b)), fix(at(c))));
            }
        }
    }
    let mut block = on_ground(points, config);
    for _ in 0..60 {
        block
            .step(Fix128::from_ratio(1, 60))
            .expect("the field has no walls");
    }
    throw("50 particles", &mut block);
}
