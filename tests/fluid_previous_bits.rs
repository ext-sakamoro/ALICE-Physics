//! The particle fluid's bits on the paths the `fluid pbf` golden of `tests/determinism_golden.rs` does not
//! step: a tank, a solid moving through the fluid in its body frame, and `Fluid::step_with_sdf`. Each digest is
//! the one of 8.0.0. An option that is off by default leaves all of them as they are.

#![cfg(feature = "std")]

use alice_physics_core::fluid::{Fluid, FluidConfig};
use alice_physics_core::fluid_boundary_map::BodyFrame;
use alice_physics_core::math::{Fix128, QuatFix, Vec3Fix};
use alice_physics_core::sdf_collider::{ClosureSdf, SdfCollider};
use sha2::{Digest, Sha256};

const TANK: &str = "e8d24eb0eec3018cd230e46c7f487276e24ff69f78d0e4c48d3e7024d77e2f58";
const MOVING_BODY: &str = "4f46dd9d37466d0da7b28d2d790a515794ffece1e596dc151f259769ea1b039a";
const CONTAINER: &str = "8c6952e8e7b72acb6111c1b3acc7ecd48e6157ad5409228846463c6b172fa03a";

fn frames(k: i64) -> Fix128 {
    Fix128::from_ratio(k, 60)
}

fn block(cells: [i64; 3], config: FluidConfig) -> Fluid {
    let s = config.rest_spacing;
    let half = s.half();
    let end = |k: i64| Fix128::from_int(k) * s - half;
    Fluid::new_block(
        Vec3Fix::new(half, half, half),
        Vec3Fix::new(end(cells[0]), end(cells[1]), end(cells[2])),
        s,
        config,
    )
}

fn plane() -> SdfCollider {
    SdfCollider::new_static(
        Box::new(ClosureSdf::new(|_, y, _| y, |_, _, _| (0.0, 1.0, 0.0))),
        Vec3Fix::ZERO,
        QuatFix::IDENTITY,
    )
    .expect("a field without walls")
}

fn ball(radius: f32) -> SdfCollider {
    let length = |x: f32, y: f32, z: f32| (x * x + y * y + z * z).sqrt();
    SdfCollider::new_static(
        Box::new(ClosureSdf::new(
            move |x, y, z| length(x, y, z) - radius,
            move |x, y, z| {
                let l = length(x, y, z).max(1e-12);
                (x / l, y / l, z / l)
            },
        )),
        Vec3Fix::ZERO,
        QuatFix::IDENTITY,
    )
    .expect("a field without walls")
}

/// Adds the state after a step to `out`: positions, velocities, densities, and every force, impulse and
/// momentum stage the fluid reports. The impulses and stages are of one step, so each step is added.
fn record(fluid: &Fluid, out: &mut Vec<u8>) {
    let mut put = |v: Vec3Fix| {
        for c in [v.x, v.y, v.z] {
            out.extend_from_slice(&c.hi.to_le_bytes());
            out.extend_from_slice(&c.lo.to_le_bytes());
        }
    };
    for v in fluid.positions.iter().chain(&fluid.velocities) {
        put(*v);
    }
    for list in [
        fluid.body_forces(),
        fluid.body_particle_forces(),
        fluid.body_impulses(),
        fluid.body_angular_impulses(),
    ] {
        for v in list {
            put(*v);
        }
    }
    put(fluid.boundary_force());
    put(fluid.wall_impulse());
    put(fluid.contact_jump());
    put(fluid.pair_angular());
    let stages = fluid.step_momentum();
    for v in [
        stages.gravity,
        stages.constraints,
        stages.contacts,
        stages.viscosity,
        stages.cohesion,
        stages.vorticity,
        stages.colliders,
        stages.damping,
    ] {
        put(v);
    }
    for d in &fluid.densities {
        out.extend_from_slice(&d.hi.to_le_bytes());
        out.extend_from_slice(&d.lo.to_le_bytes());
    }
    out.extend_from_slice(&(fluid.contact_left_inside() as u64).to_le_bytes());
}

fn compare(scene: &str, bytes: &[u8], recorded: &str) {
    let digest: String = Sha256::digest(bytes)
        .iter()
        .map(|b| format!("{b:02x}"))
        .collect();
    assert_eq!(digest, recorded, "{scene}: {} bytes", bytes.len());
}

#[test]
fn a_column_falling_apart_in_a_tank_keeps_its_bits() {
    let config = FluidConfig::default();
    let s = config.rest_spacing;
    let n = |k: i64| Fix128::from_int(k) * s;
    let mut fluid = block([4, 6, 4], config)
        .with_tank(Vec3Fix::ZERO, Vec3Fix::new(n(8), n(12), n(4)))
        .expect("the tank has a volume");
    let start = fluid.positions.clone();
    let mut pushed = false;
    let mut bytes = Vec::new();
    for _ in 0..40 {
        fluid.step(frames(1)).expect("no solids");
        record(&fluid, &mut bytes);
        pushed |= fluid.wall_impulse() != Vec3Fix::ZERO;
    }
    assert!(pushed && fluid.positions != start, "the tank never pushed");
    compare("tank", &bytes, TANK);
}

#[test]
fn a_ball_pushed_through_the_fluid_keeps_its_bits() {
    let config = FluidConfig::default();
    let s = config.rest_spacing;
    let n = |k: i64| Fix128::from_int(k) * s;
    let pad = config.kernel_radius + s;
    let reach = n(1) + pad;
    let mut fluid = block([4, 3, 4], config)
        .with_sdf_body(
            plane(),
            Vec3Fix::new(-n(8), -pad, -n(8)),
            Vec3Fix::new(n(12), n(4) + pad, n(12)),
        )
        .expect("the field has no walls")
        .with_body_in_frame(
            ball(s.to_f32()),
            Vec3Fix::new(-reach, -reach, -reach),
            Vec3Fix::new(reach, reach, reach),
        )
        .expect("the field has no walls and no pose");
    // one spacing in 10 frames, along x, turning about y
    let speed = s * Fix128::from_int(6);
    let mut touched = false;
    let mut bytes = Vec::new();
    for k in 0..40 {
        let moved = fluid.set_body_frame(
            1,
            BodyFrame {
                position: Vec3Fix::new(-n(2) + speed * frames(k), n(1), n(2)),
                rotation: QuatFix::IDENTITY,
                velocity: Vec3Fix::new(speed, Fix128::ZERO, Fix128::ZERO),
                angular_velocity: Vec3Fix::new(Fix128::ZERO, Fix128::ONE, Fix128::ZERO),
            },
        );
        assert!(moved);
        fluid.step(frames(1)).expect("no walls");
        record(&fluid, &mut bytes);
        touched |= fluid.body_impulses()[1] != Vec3Fix::ZERO;
    }
    assert!(touched, "the ball never touched the fluid");
    compare("moving body", &bytes, MOVING_BODY);
}

#[test]
fn a_block_dropped_in_a_container_keeps_its_bits() {
    let config = FluidConfig::default();
    let s = config.rest_spacing;
    let mut fluid = block([3, 3, 3], config);
    for p in &mut fluid.positions {
        p.y = p.y + s;
    }
    // a container holds the fluid where its field is negative: here above y = 0
    let floor = [SdfCollider::new_static(
        Box::new(ClosureSdf::new(|_, y, _| -y, |_, _, _| (0.0, -1.0, 0.0))),
        Vec3Fix::ZERO,
        QuatFix::IDENTITY,
    )
    .expect("a field without walls")];
    let mut held = false;
    let mut bytes = Vec::new();
    for _ in 0..40 {
        fluid.step_with_sdf(frames(1), &floor).expect("no walls");
        record(&fluid, &mut bytes);
        held |= fluid.step_momentum().colliders.y > Fix128::ZERO;
    }
    assert!(held, "the block never reached the floor");
    compare("container", &bytes, CONTAINER);
}
