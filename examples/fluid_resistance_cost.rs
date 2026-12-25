//! Temporary: what the ground resistance adds to a step, from the same places with it and without.
//! `fluid_resistance_cost <particles> <0 one piece, 1 every particle a piece> <steps> <rounds>`
#![allow(clippy::disallowed_types, clippy::disallowed_methods)]

use alice_physics_core::fluid::{Fluid, FluidConfig, GroundResistance};
use alice_physics_core::math::{Fix128, QuatFix, Vec3Fix};
use alice_physics_core::sdf_collider::{ClosureSdf, SdfCollider};
use std::time::Instant;

fn main() {
    let a: Vec<i64> = std::env::args()
        .skip(1)
        .map(|v| v.parse().expect("a whole number"))
        .collect();
    let [count, apart, steps, rounds] = a[..] else {
        panic!("four numbers")
    };
    let s = Fix128::from_ratio(53, 1000);
    let h = s + s;
    let rho = Fix128::from_int(1000);
    let config = FluidConfig {
        kernel_radius: h,
        rest_spacing: s,
        particle_mass: FluidConfig::lattice_mass(rho, h, s),
        substeps: 1,
        iterations: 4,
        viscosity: Fix128::ONE,
        vorticity_strength: Fix128::ZERO,
        gravity: Vec3Fix::new(Fix128::ZERO, Fix128::from_ratio(-76, 10), Fix128::ZERO),
        ..FluidConfig::default()
    };
    // a block on the floor, or one layer of particles further apart than the kernel radius
    let power = if apart == 1 { 2 } else { 3 };
    let mut side = 1_i64;
    while side.pow(power) < count {
        side += 1;
    }
    let gap = if apart == 1 {
        s * Fix128::from_ratio(5, 2)
    } else {
        s
    };
    let places: Vec<Vec3Fix> = (0..count)
        .map(|i| {
            let at = |k: i64| gap * Fix128::from_ratio(2 * k + 1 - side, 2);
            Vec3Fix::new(
                at(i % side),
                s * Fix128::from_int(i / side / side),
                at(i / side % side),
            )
        })
        .collect();
    let floor = SdfCollider::new_static(
        Box::new(ClosureSdf::new(|_, y, _| y, |_, _, _| (0.0, 1.0, 0.0))),
        Vec3Fix::ZERO,
        QuatFix::IDENTITY,
    )
    .expect("a field without walls");
    let reach = gap * Fix128::from_ratio(side, 2) + s * Fix128::from_int(8);
    let deep = s * Fix128::from_int(3);
    let mut fluid = Fluid::new(places, config)
        .with_sdf_body(
            floor,
            Vec3Fix::new(-reach, -deep, -reach),
            Vec3Fix::new(reach, deep, reach),
        )
        .expect("the field has no walls");
    // moving along the floor, so that there is something to slow
    for v in &mut fluid.velocities {
        v.x = Fix128::from_ratio(1, 2);
    }
    let dt = Fix128::from_ratio(1, 60);
    let on = GroundResistance::new(Fix128::from_int(10)).expect("not negative");
    for _ in 0..20 {
        fluid.step(dt).expect("the solid has no walls");
    }
    let (mut whole, mut asked) = ([0.0_f64; 2], 0.0_f64);
    let (mut pieces, mut met, mut slowed) = ((usize::MAX, 0), (usize::MAX, 0), 0);
    for _ in 0..steps {
        let (places, speeds) = (fluid.positions.clone(), fluid.velocities.clone());
        let mut least = [f64::MAX; 3];
        let mut speed = [Fix128::ZERO; 2];
        for round in 0..rounds {
            for turn in 0..2 {
                let arm = usize::from((round + turn) % 2 == 1);
                fluid.positions.clone_from(&places);
                fluid.velocities.clone_from(&speeds);
                assert!(fluid
                    .set_ground_resistance(0, if arm == 1 { on } else { GroundResistance::NONE }));
                let clock = Instant::now();
                fluid.step(dt).expect("the solid has no walls");
                least[arm] = least[arm].min(clock.elapsed().as_secs_f64());
                speed[arm] = fluid.velocities.iter().fold(Fix128::ZERO, |s, v| s + v.x);
                if arm == 1 {
                    let n = fluid.pieces().expect("the floor carries the fluid");
                    met = (met.0.min(n), met.1.max(n));
                }
            }
            let clock = Instant::now();
            let n = std::hint::black_box(fluid.count_pieces());
            least[2] = least[2].min(clock.elapsed().as_secs_f64());
            pieces = (pieces.0.min(n), pieces.1.max(n));
        }
        slowed += usize::from(speed[1] < speed[0]);
        whole[0] += least[0];
        whole[1] += least[1];
        asked += least[2];
        // on without the resistance
        fluid.positions.clone_from(&places);
        fluid.velocities.clone_from(&speeds);
        assert!(fluid.set_ground_resistance(0, GroundResistance::NONE));
        fluid.step(dt).expect("the solid has no walls");
    }
    let per = 1000.0 / steps as f64;
    println!(
        "COST {count} {} step_ms {:.3} with_ms {:.3} more_percent {:+.2} count_ms {:.4} count_percent {:.2} \
         pieces {pieces:?} met {met:?} slowed {slowed} of {steps}",
        if apart == 1 { "apart" } else { "one" },
        whole[0] * per,
        whole[1] * per,
        (whole[1] / whole[0] - 1.0) * 100.0,
        asked * per,
        asked / whole[0] * 100.0,
    );
    assert!(
        slowed as i64 == steps,
        "the resistance did nothing in some steps"
    );
}
