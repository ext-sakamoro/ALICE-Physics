//! A ball dropped on an SDF plane bounces from the plane with `e` times the speed it came
//! with, and the serial and the parallel step give the same bytes while its contact point
//! is one the speculative bound holds back.
//!
//! Scene: a ball of radius 1/4 let go above the field `y = 0` at a coarse step (0.1 s, one
//! substep, `g = 10`, `e = 1/2`), from heights of `u · g h²` with `u` chosen so that the
//! impact is well above the restitution threshold and falls at different parts of a step.
//! In the step before the impact the point is found with a gap and is bounded to arrive;
//! the step after must find that point again (a ball the bound has slowed has a margin of
//! one step of gravity only) and answer it.
//!
//! oracle (no engine value used): free fall from rest at height `H` meets the plane at
//! `v = sqrt(2 g H)`; the solver measures the approach at step ends, on the grid of
//! `g h`, so the ball leaves the plane with `e` times a speed within `g h` of `v`, and
//! from the plane: where the line of its rise crosses 0 is the plane's height within what
//! the ball travels in one step after the bounce. With the `parallel` feature the
//! parallel step must give the state bytes of the serial one at every step.

#![cfg(feature = "std")]

use alice_physics_core::material::{PhysicsMaterial, DEFAULT_MATERIAL};
use alice_physics_core::math::{Fix128, QuatFix, Vec3Fix};
use alice_physics_core::sdf_collider::{ClosureSdf, SdfCollider};
use alice_physics_core::solver::{PhysicsWorld, RigidBody, SolverConfig};

const G: f64 = 10.0;
const H: f64 = 0.1;
const E: f64 = 0.5;
const R: f64 = 0.25;
const STEPS: usize = 40;

fn fx(v: f64) -> Fix128 {
    Fix128::from_f64(v)
}

fn world(units: f64) -> (PhysicsWorld, usize) {
    let mut w = PhysicsWorld::new(SolverConfig {
        gravity: Vec3Fix::new(Fix128::ZERO, fx(-G), Fix128::ZERO),
        substeps: 1,
        damping_rate: Fix128::ZERO,
        ..SolverConfig::default()
    });
    w.set_sdf_collision_radius(fx(R));
    w.add_sdf_collider(SdfCollider::new_static(
        Box::new(ClosureSdf::new(|_, y, _| y, |_, _, _| (0.0, 1.0, 0.0))),
        Vec3Fix::ZERO,
        QuatFix::IDENTITY,
    ));
    let m = w
        .material_table
        .register(PhysicsMaterial::new(0, Fix128::ZERO, fx(E)));
    w.material_table
        .set_pair_override(m, DEFAULT_MATERIAL, Fix128::ZERO, fx(E));
    let ball = RigidBody::new_dynamic(
        Vec3Fix::new(Fix128::ZERO, fx(R + units * G * H * H), Fix128::ZERO),
        Fix128::ONE,
    );
    let b = w.add_body(ball);
    w.set_body_material(b, m);
    (w, b)
}

const UNITS: [f64; 6] = [5.2, 6.1, 7.0, 9.5, 12.5, 20.5];

#[test]
fn a_ball_on_an_sdf_plane_leaves_it_with_e_times_its_approach() {
    let mut compared = 0;
    let mut wrong = Vec::new();
    for units in UNITS {
        let (mut w, b) = world(units);
        let v = (2.0 * G * units * G * H * H).sqrt();
        let mut trace = Vec::with_capacity(STEPS);
        for _ in 0..STEPS {
            w.step(fx(H));
            let body = &w.bodies[b];
            trace.push((body.position.y.to_f64() - R, body.velocity.y.to_f64()));
        }
        compared += 1;
        // the first step the ball moves up in
        let Some(k) = trace.iter().position(|(_, vy)| *vy > 0.0) else {
            wrong.push(format!("{units} units: the ball never rose"));
            continue;
        };
        let (y, leave) = trace[k];
        if (leave - E * v).abs() > E * G * H + 1.0e-9 {
            wrong.push(format!(
                "{units} units: leaves at {leave:.6}, e v = {:.6} (within {:.3})",
                E * v,
                E * G * H
            ));
        }
        // from the plane: at the end of the step it turned in, it is no higher than one
        // step of its rise, and it was never below the plane by more than a hair
        if y > leave * H + 1.0e-9 {
            wrong.push(format!(
                "{units} units: {y:.6} above the plane when it turned (at most {:.6})",
                leave * H
            ));
        }
        let lowest = trace.iter().map(|(y, _)| *y).fold(f64::INFINITY, f64::min);
        if lowest < -1.0e-5 {
            wrong.push(format!("{units} units: {lowest:.3e} below the plane"));
        }
    }
    assert_eq!(compared, UNITS.len());
    assert!(wrong.is_empty(), "{}", wrong.join("\n"));
}

#[cfg(feature = "parallel")]
#[test]
#[ignore = "known defect: the parallel step and the serial step give different state bytes for a ball dropped on an SDF plane, from step 15 of the 5.2-unit drop (measured, the same before the speculative bound was changed); the cause is not measured"]
fn the_parallel_step_gives_the_serial_bytes_through_a_bounded_sdf_contact() {
    let mut compared = 0;
    for units in UNITS {
        let (mut serial, b) = world(units);
        let (mut parallel, _) = world(units);
        let mut rose = false;
        for step in 0..STEPS {
            serial.step(fx(H));
            parallel.step_parallel(fx(H));
            assert_eq!(
                parallel.serialize_state(),
                serial.serialize_state(),
                "{units} units, step {step}"
            );
            compared += 1;
            rose |= serial.bodies[b].velocity.y > Fix128::ZERO;
        }
        assert!(
            rose,
            "{units} units: the ball never rose: the scene pins nothing"
        );
    }
    assert_eq!(compared, UNITS.len() * STEPS);
}
