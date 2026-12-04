//! A drop at a coarse step bounces by the engine's law on both backends: at rest when the
//! approach is not above `2 |g| h`, away at `e a` from the ground when it is.
//!
//! Scene: a ball of radius 1/4 dropped from rest onto a static plane, restitution `e = 0.5`,
//! gravity 10 m/s², stepped at `h = 0.1 s` with ONE substep. So `g h = 1 m/s`, the
//! restitution threshold `2 |g| h` (derived in `analytic_restitution_threshold.rs`) is
//! 2 m/s, and one step of fall is `g h² = 0.1 m`. Heights are given in that unit.
//!
//! oracle, from the free fall alone (semi-implicit Euler, `v ← v − g h`, `y ← y + v h`):
//! after `n` steps the ball moves at `n g h` and has fallen `g h² n (n + 1) / 2`. The
//! landing step is the first `n` with `n (n + 1) / 2 >= u` for a drop of `u` units, and
//! the approach of that step, gravity included, is `a = n g h`. The law:
//!
//! - `a > 2 g h` (`n >= 3`): the ball leaves at `e a = e n g h`, and it leaves from the
//!   ground (the frame it first rises in ends with its lowest point at the ground);
//! - `a <= 2 g h` (`n <= 2`): it never rises.
//!
//! Heights are chosen away from the triangular numbers (where the fall ends exactly on the
//! ground and the landing step is a matter of rounding).
//!
//! Nothing of the engine is called for the expected values.

use alice_physics_core::material::{PhysicsMaterial, DEFAULT_MATERIAL};
use alice_physics_core::math::{Fix128, Vec3Fix};
use alice_physics_core::plane_collider::PlaneCollider;
use alice_physics_core::solver::{PhysicsWorld, RigidBody, SolverBackend, SolverConfig};
use alice_physics_core::static_collider::StaticCollider;

const G: f64 = 10.0;
const H: f64 = 0.1;
const E: f64 = 0.5;
const R: f64 = 0.25;
const STEPS: usize = 40;

fn fx(v: f64) -> Fix128 {
    Fix128::from_f64(v)
}

/// The ball's (lowest point, vertical speed) at the end of each step of a drop of
/// `units` × `g h²`
fn drop_trace(backend: SolverBackend, units: f64) -> Vec<(f64, f64)> {
    let mut w = PhysicsWorld::new(SolverConfig {
        gravity: Vec3Fix::new(Fix128::ZERO, fx(-G), Fix128::ZERO),
        solver_backend: backend,
        substeps: 1,
        damping_rate: Fix128::ZERO,
        ..SolverConfig::default()
    });
    w.add_static_collider(StaticCollider::Plane(PlaneCollider::new(
        Vec3Fix::new(Fix128::ZERO, Fix128::ONE, Fix128::ZERO),
        Fix128::ZERO,
    )));
    let m = w
        .material_table
        .register(PhysicsMaterial::new(0, fx(0.0), fx(E)));
    w.material_table
        .set_pair_override(m, DEFAULT_MATERIAL, fx(0.0), fx(E));
    let ball = RigidBody::new_dynamic(
        Vec3Fix::new(Fix128::ZERO, fx(R + units * G * H * H), Fix128::ZERO),
        Fix128::ONE,
    );
    let b = w.add_body_with_radius(ball, fx(R));
    w.set_body_material(b, m);
    let mut trace = Vec::with_capacity(STEPS);
    for _ in 0..STEPS {
        w.step(fx(H));
        let body = &w.bodies[b];
        trace.push((body.position.y.to_f64() - R, body.velocity.y.to_f64()));
    }
    trace
}

/// The landing step of a drop of `units`: the first `n` with `n (n + 1) / 2 >= units`
fn landing_step(units: f64) -> u32 {
    let mut n = 1u32;
    while f64::from(n * (n + 1)) / 2.0 < units {
        n += 1;
    }
    n
}

#[test]
fn the_landing_step_of_this_test_is_the_free_falls() {
    // 0.5 unit: reached within the first step; 1.5 and 2.9: within the second; 3.1 to 5.9:
    // the third; 6.1: the fourth
    for (units, n) in [
        (0.5, 1),
        (1.5, 2),
        (2.9, 2),
        (3.1, 3),
        (5.9, 3),
        (6.1, 4),
        (40.3, 9),
    ] {
        assert_eq!(landing_step(units), n, "{units} units");
    }
}

#[test]
fn a_coarse_drop_rests_at_the_threshold_and_leaves_the_ground_at_e_a_above_it() {
    let above = [
        3.1, 3.7, 4.5, 5.2, 5.9, 6.1, 7.0, 8.0, 9.5, 12.5, 14.0, 20.5, 40.3,
    ];
    let at_or_below = [0.5, 0.9, 1.5, 2.0, 2.5, 2.9];
    let mut wrong = Vec::new();
    let mut compared = 0;
    for backend in [SolverBackend::Xpbd, SolverBackend::Tgs] {
        for units in above {
            let n = landing_step(units);
            assert!(n >= 3, "{units} units lands in step {n}");
            let want = E * f64::from(n) * G * H;
            let trace = drop_trace(backend, units);
            compared += 1;
            match trace.iter().position(|&(_, v)| v > 1.0e-9) {
                None => wrong.push(format!(
                    "{backend:?} {units} units (approach {} g h): never rises, want {want}",
                    n
                )),
                Some(up) => {
                    let (y, v) = trace[up];
                    if (v - want).abs() > 1.0e-6 || y.abs() > 1.0e-6 {
                        wrong.push(format!(
                            "{backend:?} {units} units (approach {n} g h): leaves at {v:.4} from {y:+.4} m, want {want} from the ground"
                        ));
                    }
                }
            }
        }
        for units in at_or_below {
            let n = landing_step(units);
            assert!(n <= 2, "{units} units lands in step {n}");
            let trace = drop_trace(backend, units);
            compared += 1;
            let fastest = trace
                .iter()
                .map(|&(_, v)| v)
                .fold(f64::NEG_INFINITY, f64::max);
            if fastest > 1.0e-9 {
                wrong.push(format!(
                    "{backend:?} {units} units (approach {n} g h, not above the threshold): rises at {fastest:.4}"
                ));
            }
        }
    }
    assert_eq!(compared, 2 * (above.len() + at_or_below.len()));
    assert!(
        wrong.is_empty(),
        "{} of {compared}:\n{}",
        wrong.len(),
        wrong.join("\n")
    );
}
