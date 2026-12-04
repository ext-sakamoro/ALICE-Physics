//! PROBE (not the final oracle): what a drop does at a coarse step and one substep.
//!
//! Prints, per backend and drop height, the step the ball first rises at, the speed it
//! leaves with, the approach speed of the step before, and the apex.

use alice_physics_core::material::{PhysicsMaterial, DEFAULT_MATERIAL};
use alice_physics_core::math::{Fix128, Vec3Fix};
use alice_physics_core::plane_collider::PlaneCollider;
use alice_physics_core::solver::{PhysicsWorld, RigidBody, SolverBackend, SolverConfig};
use alice_physics_core::static_collider::StaticCollider;

const G: f64 = 10.0;
const E: f64 = 0.5;
const R: f64 = 0.25;

fn fx(v: f64) -> Fix128 {
    Fix128::from_f64(v)
}

/// (per step: lowest point, vertical speed) of a ball dropped from rest with its lowest
/// point `h` above the plane, stepped `steps` times at `dt` with one substep
fn drop_trace(backend: SolverBackend, dt: f64, h: f64, steps: usize) -> Vec<(f64, f64)> {
    let mut w = PhysicsWorld::new(SolverConfig {
        gravity: Vec3Fix::new(Fix128::ZERO, fx(-G), Fix128::ZERO),
        solver_backend: backend,
        substeps: 1,
        ..SolverConfig::default()
    });
    w.add_static_collider(StaticCollider::Plane(PlaneCollider::new(
        Vec3Fix::new(Fix128::ZERO, Fix128::ONE, Fix128::ZERO),
        Fix128::ZERO,
    )));
    let m = w
        .material_table
        .register(PhysicsMaterial::new(0, fx(0.5), fx(E)));
    w.material_table
        .set_pair_override(m, DEFAULT_MATERIAL, fx(0.5), fx(E));
    let ball = RigidBody::new_dynamic(
        Vec3Fix::new(Fix128::ZERO, fx(R + h), Fix128::ZERO),
        Fix128::ONE,
    );
    let b = w.add_body_with_radius(ball, fx(R));
    w.set_body_material(b, m);
    let mut out = Vec::with_capacity(steps);
    for _ in 0..steps {
        w.step(fx(dt));
        let body = &w.bodies[b];
        out.push((body.position.y.to_f64() - R, body.velocity.y.to_f64()));
    }
    out
}

#[test]
fn probe_what_a_coarse_drop_does() {
    let dt = 0.1;
    let unit = G * dt * dt; // the fall of one step
    for backend in [SolverBackend::Xpbd, SolverBackend::Tgs] {
        // heights in units of g dt²: the fall after n steps is n (n + 1) / 2 units
        for units in [
            0.5, 1.0, 1.5, 2.9, 3.0, 3.1, 4.5, 5.9, 6.0, 6.1, 8.0, 10.0, 15.0, 45.0,
        ] {
            let h = units * unit;
            let trace = drop_trace(backend, dt, h, 60);
            let first_up = trace.iter().position(|&(_, v)| v > 0.0);
            let line: Vec<String> = trace
                .iter()
                .take(12)
                .map(|&(y, v)| format!("({y:+.4},{v:+.3})"))
                .collect();
            let apex = first_up.map(|k| {
                trace[k..]
                    .iter()
                    .take_while(|&&(_, v)| v > 0.0)
                    .map(|&(y, _)| y)
                    .fold(f64::NEG_INFINITY, f64::max)
            });
            println!(
                "[drop probe] {backend:?} h {units:>5.1} g dt² = {h:.4} m: first rising step {first_up:?} leaves at {:?} apex {apex:?} | {}",
                first_up.map(|k| trace[k].1),
                line.join(" ")
            );
        }
    }
}
