//! Temporary: every bit of some scenes with the ground resistance, for a comparison of two builds.
use alice_physics_core::fluid::{Fluid, FluidConfig, GroundResistance};
use alice_physics_core::math::{Fix128, QuatFix, Vec3Fix};
use alice_physics_core::sdf_collider::{ClosureSdf, SdfCollider};
use std::io::Write;

fn main() {
    let path = std::env::args().nth(1).expect("a file to write");
    let mut out = std::io::BufWriter::new(std::fs::File::create(path).expect("a file"));
    let s = Fix128::from_ratio(53, 1000);
    let config = FluidConfig {
        kernel_radius: s + s,
        rest_spacing: s,
        particle_mass: FluidConfig::lattice_mass(Fix128::from_int(1000), s + s, s),
        substeps: 1,
        iterations: 4,
        viscosity: Fix128::ONE,
        gravity: Vec3Fix::new(Fix128::ZERO, Fix128::from_ratio(-76, 10), Fix128::ZERO),
        ..FluidConfig::default()
    };
    let (mut alone, mut together, mut written) = (0_usize, 0_usize, 0_usize);
    // spacing in fifths of the rest spacing: a block, one that breaks up, a spray; dropped or not
    for (gap, high, turning) in [
        (5, 0, 0),
        (5, 9, 0),
        (9, 2, 0),
        (10, 0, 1),
        (13, 0, 0),
        (13, 4, 1),
    ] {
        // a spray lies in one layer, wider than the kernel reaches, and drifts apart slowly
        let spray = gap > 10;
        let (row, calm) = if spray { (16, 10) } else { (9, 1) };
        let gap = s * Fix128::from_ratio(gap, 5);
        let places: Vec<Vec3Fix> = (0..250_i64)
            .map(|i| {
                let level = |k: i64| {
                    gap * Fix128::from_ratio(2 * k - row + 1, 2) + s * Fix128::from_ratio(i % 7, 90)
                };
                Vec3Fix::new(
                    level(i % row),
                    s * Fix128::from_int(high) + gap * Fix128::from_int(i / (row * row)),
                    level(i / row % row),
                )
            })
            .collect();
        let floor = SdfCollider::new_static(
            Box::new(ClosureSdf::new(|_, y, _| y, |_, _, _| (0.0, 1.0, 0.0))),
            Vec3Fix::ZERO,
            QuatFix::IDENTITY,
        )
        .expect("a field without walls");
        let wide = s * Fix128::from_int(40);
        let deep = s * Fix128::from_int(3);
        let mut fluid = Fluid::new(places, config)
            .with_sdf_body(
                floor,
                Vec3Fix::new(-wide, -deep, -wide),
                Vec3Fix::new(wide, deep, wide),
            )
            .expect("the field has no walls");
        assert!(fluid.set_ground_resistance(
            0,
            GroundResistance::new(Fix128::from_int(10)).expect("not negative")
        ));
        for (i, v) in fluid.velocities.iter_mut().enumerate() {
            let i = i as i64;
            v.x = Fix128::from_ratio(i % 11 - 3 - turning * 9, 7 * calm);
            v.z = Fix128::from_ratio(4 - i % 13, 9 * calm);
        }
        for _ in 0..60 {
            fluid
                .step(Fix128::from_ratio(1, 60))
                .expect("the solid has no walls");
            match fluid.pieces() {
                Some(n) if n > 125 => alone += 1,
                Some(_) => together += 1,
                None => {}
            }
            let drags = fluid.ground_resistance_impulses();
            let force = fluid.boundary_force();
            let numbers = fluid
                .positions
                .iter()
                .chain(&fluid.velocities)
                .chain(fluid.body_particle_forces())
                .chain(fluid.body_forces())
                .chain(fluid.body_impulses())
                .chain(fluid.body_angular_impulses())
                .chain([&force])
                .chain(drags.iter().map(|d| &d.impulse))
                .flat_map(|v| [v.x, v.y, v.z])
                .chain(drags.iter().map(|d| d.loaded_time));
            for x in numbers {
                out.write_all(&x.hi.to_le_bytes()).expect("room");
                out.write_all(&x.lo.to_le_bytes()).expect("room");
                written += 1;
            }
        }
    }
    out.flush().expect("room");
    println!("BITS numbers {written} steps with over 125 pieces {alone}, with fewer {together}");
    assert!(alone > 30 && together > 30, "not both kinds of steps");
}
