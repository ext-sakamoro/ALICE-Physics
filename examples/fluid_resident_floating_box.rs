//! Production entry point for `alice_physics_core::fluid_participant`: a box of density
//! 500 kg/m^3 dropped into a closed tank of water floats, through `PhysicsWorld::step`.
//!
//! The water is a `Fluid` (PBF) living in the world as a `FluidParticipant`; the box is a
//! rigid body coupled to it by its stable id (`PhysicsWorld::body_stable_id`), so the water
//! pushes the body and the body's solid moves the water, both ways. The example also shows
//! the two refusals: a collider with a pose of its own (`Fluid::with_body_in_frame`) and a
//! body coupled twice.
//!
//! What it checks, from the closed form (Archimedes): a box of side `a` and density
//! `rho_b` floats with the draft `d = a rho_b / rho_w`, here half its side, so its centre
//! settles near the water surface. After 3 s it asserts the box is held up (it has not
//! fallen through to the floor: its centre is above `a/2`) and is moving slowly.
//!
//! ```bash
//! cargo run --release --example fluid_resident_floating_box --features std
//! ```
//!
//! Author: Moroya Sakamoto

use alice_physics_core::fluid::{Fluid, FluidConfig, MovingBodyRefusal};
use alice_physics_core::fluid_participant::{FluidParticipant, FluidParticipantError};
use alice_physics_core::math::{Fix128, QuatFix, Vec3Fix};
use alice_physics_core::sdf_collider::{ClosureSdf, SdfCollider};
use alice_physics_core::sleeping::SleepConfig;
use alice_physics_core::solver::{PhysicsWorld, RigidBody, SolverConfig};

const S: f64 = 0.1;
const SIDE: f64 = 0.2;

fn fx(x: f64) -> Fix128 {
    Fix128::from_f64(x)
}

fn v(x: f64, y: f64, z: f64) -> Vec3Fix {
    Vec3Fix::new(fx(x), fx(y), fx(z))
}

/// The box `[-a/2, a/2]^3` in its body frame, with its closed-form outward normal
fn box_solid(position: Vec3Fix) -> SdfCollider {
    let h = (SIDE / 2.0) as f32;
    let field = ClosureSdf::new(
        move |x, y, z| {
            let q = [x.abs() - h, y.abs() - h, z.abs() - h];
            let outside = {
                let (a, b, c) = (q[0].max(0.0), q[1].max(0.0), q[2].max(0.0));
                (a * a + b * b + c * c).sqrt()
            };
            outside + q[0].max(q[1]).max(q[2]).min(0.0)
        },
        move |x, y, z| {
            let q = [x.abs() - h, y.abs() - h, z.abs() - h];
            let s = |c: f32| if c < 0.0 { -1.0 } else { 1.0 };
            if q[0] >= q[1] && q[0] >= q[2] {
                (s(x), 0.0, 0.0)
            } else if q[1] >= q[2] {
                (0.0, s(y), 0.0)
            } else {
                (0.0, 0.0, s(z))
            }
        },
    );
    SdfCollider::new_static(Box::new(field), position, QuatFix::IDENTITY)
        .expect("a box without walls")
}

fn main() {
    let (w, top) = (0.8, 0.4);
    let s = fx(S);
    let h = s * Fix128::from_int(2);
    let config = FluidConfig {
        rest_spacing: s,
        kernel_radius: h,
        rest_density: fx(1000.0),
        particle_mass: FluidConfig::lattice_mass(fx(1000.0), h, s),
        ..FluidConfig::default()
    };
    let cells = (w / S).round() as i64;
    let rows = (top / S).round() as i64;
    let mut water = Vec::new();
    for i in 0..cells {
        for j in 0..rows {
            for k in 0..cells {
                let at = |n: i64| (n as f64 + 0.5) * S;
                water.push(v(at(i), at(j), at(k)));
            }
        }
    }
    let n = water.len();
    let fluid = Fluid::new(water, config).with_boundary(Fluid::box_boundary(
        Vec3Fix::ZERO,
        v(w, 1.2, w),
        s,
        2,
    ));
    let reach = SIDE / 2.0 + 2.0 * S + 0.1;
    let (lo, hi) = (v(-reach, -reach, -reach), v(reach, reach, reach));

    // refusal: a moving solid has the body pose as its only transform
    let posed =
        Fluid::new(Vec::new(), config).with_body_in_frame(box_solid(v(0.1, 0.0, 0.0)), lo, hi);
    assert!(matches!(posed, Err(MovingBodyRefusal::ColliderPose)));

    let dt = Fix128::from_ratio(1, 60);
    let mut world = PhysicsWorld::new(SolverConfig {
        gravity: config.gravity,
        ..SolverConfig::default()
    });
    world.set_sleep_config(SleepConfig {
        time_to_sleep: Fix128::from_int(1_000_000),
        ..SleepConfig::default()
    });
    let mass = fx(500.0 * SIDE * SIDE * SIDE);
    let body = world.add_body(RigidBody::new(v(w / 2.0, top + 0.2, w / 2.0), mass));
    let id = world
        .body_stable_id(body)
        .expect("a body added to the world has a stable id");

    let mut resident = FluidParticipant::new(fluid, dt).expect("retention 0.99 per frame");
    resident
        .couple(id, box_solid(Vec3Fix::ZERO), lo, hi)
        .expect("coupled");
    assert!(matches!(
        resident.couple(id, box_solid(Vec3Fix::ZERO), lo, hi),
        Err(FluidParticipantError::AlreadyCoupled)
    ));
    // a body that was never coupled is not decoupled
    assert!(!resident.decouple(id + 1));
    assert_eq!(resident.coupled(), &[id]);
    world
        .add_participant(Box::new(resident))
        .expect("registered");

    println!(
        "{n} water particles, box of {:.1} kg dropped from {:.2} m",
        mass.to_f64(),
        top + 0.2
    );
    for frame in 1..=180 {
        assert_eq!(world.step(dt), Ok(()), "frame {frame}");
        assert_eq!(world.fault(), None, "frame {frame}");
        if frame % 30 == 0 {
            let b = &world.bodies[body];
            println!(
                "t = {:.1} s: box centre y = {:.3} m, v_y = {:+.3} m/s",
                f64::from(frame) / 60.0,
                b.position.y.to_f64(),
                b.velocity.y.to_f64()
            );
        }
    }
    let b = &world.bodies[body];
    let (y, vy) = (b.position.y.to_f64(), b.velocity.y.to_f64());
    assert!(
        y > SIDE / 2.0 + S / 2.0,
        "the box is held up by the water (centre at {y} m)"
    );
    assert!(
        vy.abs() < 0.5,
        "the box is nearly at rest after 3 s (v_y = {vy} m/s)"
    );
    println!(
        "floats: centre {y:.3} m (surface at {top} m, closed-form draft {:.2} m)",
        SIDE / 2.0
    );
}
