//! A body set down on the ground stays down: restitution never turns the weight of a
//! resting body into a bounce, at any step, gravity or substep count.
//!
//! Scene: a ball of radius 1/4 on a static plane, restitution 0.9 (a lively material, so a
//! wrongly applied restitution shows), placed touching the plane or let go from a small
//! height: `k / 4` of one substep's fall `g h²`, `k = 0 .. 4`. A fall of at most one
//! substep's worth meets the plane at no more than `g h`, plus the substep's own gravity:
//! an approach of at most `2 g h`, which the restitution threshold (strict, derived in
//! `analytic_restitution_threshold.rs`) leaves at rest.
//!
//! Swept: both backends; gravity 9.81, 10, 1.625 and the dyadic 8 and 16 m/s²; steps of
//! 1/30, 1/60, 1/120 s, 0.1 s and the dyadic 1/32 and 1/64 s; 1, 2, 4 and 8 substeps. With
//! dyadic `g` and `h` every product is exact in the fixed-point arithmetic, so the cases
//! where the approach EQUALS `2 g h` to the last bit are among them.
//!
//! oracle (no engine value used): the ball never moves up faster than a tenth of what a
//! bounce at the threshold would give, `0.1 · e · 2 g h`; it never rises above where it
//! started by more than one substep of fall; and after the first second its kinetic plus
//! potential energy is not above what it started with.

use alice_physics_core::material::{PhysicsMaterial, DEFAULT_MATERIAL};
use alice_physics_core::math::{Fix128, Vec3Fix};
use alice_physics_core::plane_collider::PlaneCollider;
use alice_physics_core::solver::{PhysicsWorld, RigidBody, SolverBackend, SolverConfig};
use alice_physics_core::static_collider::StaticCollider;

const E: f64 = 0.9;
const R: f64 = 0.25;

/// What a resting ball did over the run: (fastest upward speed, highest lowest-point above
/// the start, highest energy per unit mass after the first second above the start's)
fn rest(
    backend: SolverBackend,
    g: Fix128,
    dt: Fix128,
    substeps: usize,
    quarter_falls: i64,
) -> (f64, f64, f64) {
    let h = dt / Fix128::from_int(substeps as i64);
    let start = g * h * h * Fix128::from_ratio(quarter_falls, 4);
    let mut w = PhysicsWorld::new(SolverConfig {
        gravity: Vec3Fix::new(Fix128::ZERO, -g, Fix128::ZERO),
        solver_backend: backend,
        substeps,
        damping_rate: Fix128::ZERO,
        ..SolverConfig::default()
    });
    w.add_static_collider(StaticCollider::Plane(PlaneCollider::new(
        Vec3Fix::new(Fix128::ZERO, Fix128::ONE, Fix128::ZERO),
        Fix128::ZERO,
    )));
    let m = w.material_table.register(PhysicsMaterial::new(
        0,
        Fix128::from_ratio(1, 2),
        Fix128::from_f64(E),
    ));
    w.material_table.set_pair_override(
        m,
        DEFAULT_MATERIAL,
        Fix128::from_ratio(1, 2),
        Fix128::from_f64(E),
    );
    let radius = Fix128::from_f64(R);
    let ball = RigidBody::new_dynamic(
        Vec3Fix::new(Fix128::ZERO, radius + start, Fix128::ZERO),
        Fix128::ONE,
    );
    let b = w.add_body_with_radius(ball, radius);
    w.set_body_material(b, m);
    let (gf, dtf, y0) = (g.to_f64(), dt.to_f64(), start.to_f64());
    let energy0 = gf * y0;
    let steps = (3.0 / dtf).ceil() as usize;
    let after = (1.0 / dtf).ceil() as usize;
    let (mut up, mut high, mut energy) = (f64::NEG_INFINITY, f64::NEG_INFINITY, f64::NEG_INFINITY);
    for step in 0..steps {
        w.step(dt);
        let body = &w.bodies[b];
        let (y, v) = (
            (body.position.y - radius).to_f64(),
            body.velocity.y.to_f64(),
        );
        up = up.max(v);
        high = high.max(y - y0);
        if step >= after {
            energy = energy.max(0.5 * v * v + gf * y - energy0);
        }
    }
    (up, high, energy)
}

#[test]
fn a_ball_set_down_stays_down_at_every_step_gravity_and_substep_count() {
    let gravities = [
        Fix128::from_f64(9.81),
        Fix128::from_int(10),
        Fix128::from_f64(1.625),
        Fix128::from_int(8),
        Fix128::from_int(16),
    ];
    let steps = [
        Fix128::from_ratio(1, 30),
        Fix128::from_ratio(1, 60),
        Fix128::from_ratio(1, 120),
        Fix128::from_ratio(1, 10),
        Fix128::from_ratio(1, 32),
        Fix128::from_ratio(1, 64),
    ];
    let mut wrong = Vec::new();
    let mut compared = 0;
    let (mut worst_up, mut worst_high) = (0.0f64, 0.0f64);
    for backend in [SolverBackend::Xpbd, SolverBackend::Tgs] {
        for g in gravities {
            for dt in steps {
                for substeps in [1usize, 2, 4, 8] {
                    for quarter_falls in 0..=4 {
                        let (up, high, energy) = rest(backend, g, dt, substeps, quarter_falls);
                        compared += 1;
                        let h = dt.to_f64() / substeps as f64;
                        let gh = g.to_f64() * h;
                        let bounce = 0.1 * E * 2.0 * gh;
                        worst_up = worst_up.max(up / (E * 2.0 * gh));
                        worst_high = worst_high.max(high / (gh * h));
                        if up > bounce || high > gh * h || energy > 1.0e-9 {
                            wrong.push(format!(
                                "{backend:?} g {} dt {} substeps {substeps} start {quarter_falls}/4 g h²: up {up:.3e} (limit {bounce:.3e}), rise {high:.3e} (limit {:.3e}), energy {energy:+.3e}",
                                g.to_f64(),
                                dt.to_f64(),
                                gh * h
                            ));
                        }
                    }
                }
            }
        }
    }
    println!(
        "[rest] {compared} cases: fastest upward speed {worst_up:.4} of a threshold bounce, highest rise {worst_high:.4} of one substep's fall"
    );
    assert_eq!(compared, 2 * 5 * 6 * 4 * 5);
    assert!(
        wrong.is_empty(),
        "{} of {compared}:\n{}",
        wrong.len(),
        wrong
            .iter()
            .take(40)
            .cloned()
            .collect::<Vec<_>>()
            .join("\n")
    );
}
